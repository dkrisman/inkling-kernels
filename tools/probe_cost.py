"""In-chain cost of synthetic per-row kernels inserted before every layer visit (3-row verify)."""
import os, sys, time, statistics as st
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, _ROOT + "/experiments"]
import mlx.core as mx
import decode_bench as db
from pathlib import Path

K = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"
SRC = """
    uint row = threadgroup_position_in_grid.x / G;
    uint part = threadgroup_position_in_grid.x % G;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float red[TG / 32];
    size_t base = (size_t)row * H;
    float scale = 1.0f;
    for (int rep = 0; rep < NRED; ++rep) {
        float ss = 0.0f;
        for (uint h = tid; h < H; h += TG) { float v = float(x[base + h]) * scale; ss += v * v; }
        ss = simd_sum(ss);
        if (lane == 0) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t = 0.0f;
        for (uint j = 0; j < TG / 32; ++j) t += red[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale = (t > 1e30f) ? 0.5f : 1.0f;
    }
    for (uint h = part * (H / G) + tid; h < (part + 1) * (H / G); h += TG) out[base + h] = T(float(x[base + h]) * scale);
"""
kern = mx.fast.metal_kernel(name="probe_rowk", input_names=["x"], output_names=["out"], source=SRC)

def probe(h, tg, g, nred):
    b, L, H = h.shape
    return kern(inputs=[h], template=[("T", h.dtype), ("H", H), ("TG", tg), ("G", g), ("NRED", nred)],
                grid=(L * g * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[h.shape], output_dtypes=[h.dtype])[0]


def ar_kernel(nb, flags):
    import attnres
    key = (nb, flags)
    if key in _ARK: return _ARK[key]
    k0 = attnres._kernel(nb, 1)
    src = attnres._kernel.__code__  # unused
    import inspect
    # rebuild attnres source text with flags applied
    srcs = [f"b{i}" for i in range(nb)]
    ns = nb + 1
    loads = "\n".join(f"        float s{i} = {name}[base + h];" for i, name in enumerate(srcs))
    loads += f"\n        float s{nb} = pn[base + h];" if "nopnw" not in flags else f"\n        float s{nb} = float(p[base + h]) * inv;"
    if "nosrc" in flags:
        loads = "\n".join(f"        float s{i} = float(p[base + h]);" for i in range(nb)) + f"\n        float s{nb} = float(p[base + h]) * inv;"
    dots = "\n".join(f"        acc[{i}] += s{i} * qv;" for i in range(ns))
    mix = " + ".join(f"w[{i}] * s{i}" for i in range(ns))
    red2 = "simd" in flags
    source = f"""
    constexpr uint NS = {ns};
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t base = (size_t)row * H;
    threadgroup float r0[TG / 32];
    float ss = 0.0f;
    for (uint h = tid; h < H; h += TG) {{ float v = float(p[base + h]); ss += v * v; }}
    ss = simd_sum(ss);
    if (lane == 0) r0[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0; j < TG / 32; ++j) tot += r0[j];
    float inv = metal::precise::rsqrt(tot / H + 1e-6f);
    {"" if "nopnw" in flags else "for (uint h = tid; h < H; h += TG) pn[base + h] = float(p[base + h]) * inv; threadgroup_barrier(mem_flags::mem_device);"}
    float acc[NS];
    for (uint i = 0; i < NS; ++i) acc[i] = 0.0f;
    for (uint h = tid; h < H; h += TG) {{
{loads}
        float qv = query[h];
{dots}
    }}
    threadgroup float red[NS][TG / 32];
    threadgroup float wsh[NS];
    for (uint i = 0; i < NS; ++i) {{
        float v = simd_sum(acc[i]);
        if (lane == 0) red[i][sg] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS];
    {"if (sg < NS) { float v = lane < TG / 32 ? red[sg][lane] : 0.0f; v = simd_sum(v); if (lane == 0) wsh[sg] = v * scale[0]; } threadgroup_barrier(mem_flags::mem_threadgroup); for (uint i = 0; i < NS; ++i) w[i] = wsh[i];" if red2 else "for (uint i = 0; i < NS; ++i) { float t = 0.0f; for (uint j = 0; j < TG / 32; ++j) t += red[i][j]; w[i] = t * scale[0]; }"}
    float m = -INFINITY;
    for (uint n = 0; n < NS; ++n) m = max(m, w[n]);
    float z = 0.0f;
    for (uint n = 0; n < NS; ++n) {{ w[n] = metal::exp(w[n] - m); z += w[n]; }}
    for (uint n = 0; n < NS; ++n) w[n] /= z;
    for (uint h = tid; h < H; h += TG) {{
{loads if "nomix" not in flags else f"        float s0 = float(p[base + h]); float s{nb} = s0;"}
        out[base + h] = {mix if "nomix" not in flags else "w[0] * s0"};
    }}
"""
    k = mx.fast.metal_kernel(name=f"probe_ar_{nb}_{flags.replace(',', '_')}", input_names=[*srcs, "p", "query", "scale"],
                             output_names=["out", "pn"], source=source)
    _ARK[key] = k
    return k
_ARK = {}

VAR = {"none": None}
def main():
    model, tok = db.load()
    db.install_kernels(model, K)
    from omlx.patches.inkling2 import model as M
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    cur = {"v": None}
    orig = M.Inkling2Layer.__call__
    def call(self, h, blocks, cache=None, bank=None, tau=None):
        v = cur["v"]
        if v is not None:
            kind, n, tg, g, nred = v
            for _ in range(n):
                if kind == "ew":
                    h = h * mx.array(1.0, h.dtype)
                elif kind.startswith("ar") and ("attn_input" not in self or not blocks):
                    h = h * mx.array(1.0, h.dtype); h = h * mx.array(1.0, h.dtype)
                elif kind.startswith("ar"):
                    q_in = self.attn_input
                    fl = kind[3:] if len(kind) > 2 else ""
                    b_, L_, H_ = h.shape
                    bl = blocks[:0] if "nb0" in fl else (blocks[:1] if "nb1" in fl else blocks)
                    fl = fl.replace("nb0", "").replace("nb1", "")
                    mixd, _ = ar_kernel(len(bl), fl)(inputs=[*bl, h, q_in.query.reshape(-1), q_in._rms_scale],
                        template=[("H", H_), ("TG", 768)], grid=(L_ * 768, 1, 1), threadgroup=(768, 1, 1),
                        output_shapes=[(b_, L_, 1, H_), (b_, L_, H_)], output_dtypes=[mx.float32, mx.float32])
                    h = h + (mixd[:, :, 0] * 0).astype(h.dtype)
                else:
                    h = probe(h, tg, g, nred)
        return orig(self, h, blocks, cache=cache, bank=bank, tau=tau)
    M.Inkling2Layer.__call__ = call
    import overlap
    overlap._ORIG_LAYER = call if overlap._ORIG_LAYER is orig else overlap._ORIG_LAYER
    toks = tok.encode(Path(_ROOT, "NOTES.md").read_text()) * 4
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:1024]]), cache=cache))
    pos = [1024]
    def block():
        p = pos[0]
        t0 = time.perf_counter()
        out = bg._call_backbone_captured(model, mx.array([toks[p:p + 3]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        dt = time.perf_counter() - t0
        model.mtp_partial_rollback(cache, 0, 2)
        pos[0] = p + 1
        return dt
    variants = [("base", None), ("ew x2", ("ew", 2, 0, 0, 0)), ("ar", ("ar", 2, 0, 0, 0)),
                ("ar nb0", ("ar:nb0", 2, 0, 0, 0)), ("ar nb1", ("ar:nb1", 2, 0, 0, 0)),
                ("row768 r1", ("k", 2, 768, 1, 1)), ("row768 r2", ("k", 2, 768, 1, 2))]
    _unused2 = [
                ("ar nopnw", ("ar:nopnw", 2, 0, 0, 0)), ("ar simd", ("ar:simd", 2, 0, 0, 0)),
                ("ar nomix", ("ar:nomix", 2, 0, 0, 0)), ("ar nosrc", ("ar:nosrc,nopnw", 2, 0, 0, 0)),
                ("ar all", ("ar:nopnw,simd", 2, 0, 0, 0))]
    _unused = [("ew x4", ("ew", 4, 0, 0, 0)),
                ("row768 r0 x4", ("k", 4, 768, 1, 0)), ("row768 r1 x4", ("k", 4, 768, 1, 1)),
                ("row768 r3 x4", ("k", 4, 768, 1, 3)), ("row256 r1 x4", ("k", 4, 256, 1, 1)),
                ("g8x768 r1 x4", ("k", 4, 768, 8, 1)), ("g8x256 r1 x4", ("k", 4, 256, 8, 1))]
    res = {k: [] for k, _ in variants}
    for r in range(3):
        for name, v in variants:
            cur["v"] = v
            for _ in range(5): block()
            res[name].append(1000 * st.median([block() for _ in range(40)]))
    base = st.median(res["base"])
    for name, v in variants:
        m = st.median(res[name])
        n = v[1] if v else 1
        print(f"{name:14s} {m:6.2f} ms  -> {1000 * (m - base) / (48 * n):5.2f} us per inserted kernel")
main()
