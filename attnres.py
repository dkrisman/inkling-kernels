"""Attention-residual mix with the unit-RMS of the partial sum folded in.

Stock, per mix (two per layer visit: attention input and MLP input):
    p_n = rms_norm(p.astype(fp32))          # 1-2 ops on the critical path
    mix = kernels.attn_res_mix(blocks, p_n, query, scale)
Here one kernel (one threadgroup per row, like the stock kernel) reduces the
row, normalizes it, writes p_n (still needed: the attention side appends it to
the blocks at a boundary) and mixes, in the stock kernel's order of operations.
"""

from __future__ import annotations

import mlx.core as mx


def _LW(layer):
    """Loop-controller weights (down, gain_forget) in loopmix's kernel layout when loopmix converted
    them (kept beside the originals, which oMLX's own loop path reads, 0.8.4 and 0.8.5), else the originals."""
    w = layer.__dict__.get("_ik_loop")
    return w if w is not None else (layer.loop_down, layer.loop_gain_forget)

_TG = int(__import__("os").environ.get("INKLING_ATTNRES_TG", "768"))
# Cost probe (values unchanged): the work this kernel would take over if it also did the previous
# visit's expert sum, short conv and residual (moe_dd's KS): per channel 4 rows x 8 slot loads with
# their coefficients, 4 taps, a residual, and the block-output and conv-window stores.
PROBE = int(__import__("os").environ.get("INKLING_ATTNRES_PROBE", "0"))
_probe_buf = None
_kernels: dict = {}


def _kernel(blocks: int, queries: int):
    key = (blocks, queries)
    k = _kernels.get(key)
    if k is not None:
        return k
    srcs = [f"b{i}" for i in range(blocks)]
    loads = "\n".join(f"        float s{i} = {name}[base + h];" for i, name in enumerate(srcs))
    loads += f"\n        float s{blocks} = pn[base + h];"
    ns = blocks + 1
    dots = "\n".join(f"        acc[{i} * Q + qi] += s{i} * qv;" for i in range(ns))
    mix = " + ".join(f"w[{i} * Q + qi] * s{i}" for i in range(ns))
    source = f"""
    constexpr uint NS = {ns};
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t base = (size_t)row * H;
#if PROBE
    for (uint h = tid; h < H; h += TG) {{
        float win[4];
        for (uint r4 = 0; r4 < 4; ++r4) {{
            float tot = 0.0f;
            for (uint k = 0; k < 8; ++k) tot += float(zp[(size_t)(r4 * 8 + k) * H + h]) * zc[r4 * 8 + k];
            win[r4] = float(bfloat(tot));
        }}
        float a = float(zt[h * 4]) * win[0];
        for (uint j = 1; j < 4; ++j) a = a + float(zt[h * 4 + j]) * win[j];
        const float v = float(bfloat((float(bfloat(a)) + win[3]) * zc[0])) + float(p[base + h]);
        hx[base + h] = bfloat(v);
        xpx[base + h] = win[3];
    }}
#endif
    // unit RMS of the partial sum (stock: mx.fast.rms_norm(p.astype(fp32), None, 1e-6))
    threadgroup float r0[TG / 32];
    float ss = 0.0f;
    for (uint h = tid; h < H; h += TG) {{ float v = float(p[base + h]); ss += v * v; }}
    ss = simd_sum(ss);
    if (lane == 0) r0[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0; j < TG / 32; ++j) tot += r0[j];
    float inv = metal::precise::rsqrt(tot / H + 1e-6f);
    for (uint h = tid; h < H; h += TG) pn[base + h] = float(p[base + h]) * inv;
    threadgroup_barrier(mem_flags::mem_device);
    // stock attn_res mix
    float acc[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;
    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            float qv = query[qi * H + h];
{dots}
        }}
    }}
    threadgroup float red[NS * Q][TG / 32];
    for (uint i = 0; i < NS * Q; ++i) {{
        float v = simd_sum(acc[i]);
        if (lane == 0) red[i][sg] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) {{
        float t = 0.0f;
        for (uint j = 0; j < TG / 32; ++j) t += red[i][j];
        w[i] = t * scale[0];
    }}
    for (uint qi = 0; qi < Q; ++qi) {{
        float m = -INFINITY;
        for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {{
            w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);
            z += w[n * Q + qi];
        }}
        for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;
    }}
    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            out[((size_t)row * Q + qi) * H + h] = {mix};
        }}
    }}
"""
    k = mx.fast.metal_kernel(
        name=f"inkling_attn_res_rms_{blocks}_{queries}",
        input_names=[*srcs, "p", "query", "scale"] + (["zp", "zc", "zt"] if PROBE else []),
        output_names=["out", "pn"] + (["hx", "xpx"] if PROBE else []),
        source=source,
        header="#define PROBE %d\n" % PROBE,
    )
    _kernels[key] = k
    return k


def attn_res_rms(blocks: list, p: mx.array, query: mx.array, scale_arr: mx.array):
    """``p``: raw partial sum [B, L, H] (any float dtype). Returns (mix [B, L, Q, H], p_n [B, L, H] fp32)."""
    b, length, hidden = p.shape
    nq = query.shape[0]
    k = _kernel(len(blocks), nq)
    extra, eshapes, etypes = [], [], []
    if PROBE:
        global _probe_buf
        if _probe_buf is None:
            _probe_buf = (mx.random.normal((32, hidden)).astype(mx.bfloat16), mx.random.normal((1024,)),
                          mx.random.normal((hidden, 4)).astype(mx.bfloat16))
            mx.eval(*_probe_buf)
        extra = list(_probe_buf)
        eshapes, etypes = [(b, length, hidden), (b, length, hidden)], [mx.bfloat16, mx.float32]
    outs = k(
        inputs=[*blocks, p, query, scale_arr, *extra],
        template=[("H", hidden), ("Q", nq), ("TG", _TG)],
        grid=(b * length * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(b, length, nq, hidden), (b, length, hidden), *eshapes],
        output_dtypes=[mx.float32, mx.float32, *etypes],
    )
    return outs[0], outs[1]


def prepare(layer) -> None:
    """Eager per-layer scale constants (never built inside a trace)."""
    for name in ("attn_input", "mlp_input"):
        q = layer.get(name) if hasattr(layer, "get") else getattr(layer, name, None)
        if q is not None:
            s = mx.array([q.scale], dtype=mx.float32)
            mx.eval(s)
            object.__setattr__(q, "_rms_scale", s)


def _post_fused(self, out, gate, h, mlp_blocks, s2, s3, messages=None):
    """Stock ``Inkling2Layer._post`` with the MLP-input unit-RMS folded into the mix."""
    from omlx.patches.inkling2 import kernels
    from omlx.patches.inkling2 import model as M

    q = self.mlp_input
    if "_rms_scale" not in getattr(q, "__dict__", {}) or not all(x.dtype == mx.float32 for x in mlp_blocks):
        return _ORIG_POST(self, out, gate, h, mlp_blocks, s2, s3, messages)
    if _STOCK_PREFILL and h.shape[1] > _PREFILL_ROWS:
        # oMLX's own _post (0.8.4 and 0.8.5) (fused attn-res, loop path, expert MMA) is faster on prefill chunks
        return _ORIG_POST(self, out, gate, h, mlp_blocks, s2, s3, messages)
    a = self.attn.output(out, gate)
    residual, s2 = kernels.short_conv(
        a, self.attn_conv, s2, self._conv_scale,
        residual=None if self.is_boundary else h, out_dtype=mx.float32,
    )
    mix, _ = attn_res_rms(mlp_blocks, residual, q.query, q._rms_scale)
    y = mix[:, :, 0]
    if messages is not None:
        y = M._mix_messages(
            y[None], messages[None, :, :, 3], _LW(self)[0][3:], _LW(self)[1][3:],
        ).squeeze(0)
    m = self.mlp(M._norm(self.mlp_norm, y).astype(h.dtype))
    h, s3 = kernels.short_conv(m, self.mlp_conv, s3, self._conv_scale, residual=residual, dtype=h.dtype)
    return h, s2, s3


_ORIG_POST = None
_STOCK_PREFILL = False   # set at install: oMLX 0.8.4+ (Inkling2Layer._post_attn) has fused prefill stages
_PREFILL_ROWS = int(__import__("os").environ.get("INKLING_WIDE_ROWS", "16"))


def install_text_model(text_model) -> int:
    """Folds the unit-RMS into the MLP-input mix (here) and, when preproj is
    installed, into the attention-input mix (preproj._pre_fused checks for it)."""
    global _ORIG_POST
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None):
        return 0
    global _STOCK_PREFILL
    _STOCK_PREFILL = hasattr(M.Inkling2Layer, "_post_attn") and __import__("os").environ.get("INKLING_ATTNRES_STOCK_PREFILL", "1") == "1"
    if _ORIG_POST is None:
        _ORIG_POST = M.Inkling2Layer._post
        M.Inkling2Layer._post = _post_fused
    for layer in text_model.layers:
        prepare(layer)
    return len(text_model.layers)


def install(model) -> int:
    return install_text_model(model.model)
