"""Loop messages once per pass (INKLING_LOOPMSG=1).

At the start of loop passes 2 and 3 the model freezes the previous pass's block summaries into a
message bank, and each of the 12 core layers reads it with its own 4 learned queries
(``layer.loop_message(*bank)``): 24 small dispatches of 3 threadgroups per verify block, all on the
same inputs. Here the first core visit of a pass computes all 12 layers' messages in one dispatch
(one threadgroup per layer and token row, the same per-query code and threadgroup size as oMLX's
attn_res kernel at Q = 4, so every message is bit-identical) into a [12, B, L, 4, H] buffer; the other visits take
their contiguous slice. Only for blocks of up to ROWS_MAX token rows (verify and decode); prefill
keeps the per-layer path.
"""

from __future__ import annotations

import logging
import os

import mlx.core as mx

import loopmix

log = logging.getLogger("inkling_kernels")

ROWS_MAX = int(os.environ.get("INKLING_LOOPMSG_ROWS", "16"))
_K: dict = {}
_S = {"on": True, "cache": None, "calls": 0, "batched": 0}


def _kernel(blocks: int, queries: int):
    """oMLX's _attn_res_kernel(blocks, queries) source with a group axis: threadgroup (row, g)
    reads query rows g*Q .. g*Q+Q-1 and writes out[g, row]."""
    key = (blocks, queries)
    k = _K.get(key)
    if k is not None:
        return k
    srcs = [f"b{i}" for i in range(blocks)] + ["p"]
    loads = "\n".join(f"        float s{i} = {name}[base + h];" for i, name in enumerate(srcs))
    dots = "\n".join(f"        acc[{i} * Q + qi] += s{i} * qv;" for i in range(len(srcs)))
    mix = " + ".join(f"w[{i} * Q + qi] * s{i}" for i in range(len(srcs)))
    source = f"""
    constexpr uint NS = {len(srcs)};
    uint row = threadgroup_position_in_grid.x;
    uint g = threadgroup_position_in_grid.y;
    uint rows = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t base = (size_t)row * H;
    const device float* qg = query + (size_t)g * Q * H;
    float acc[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;
    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            float qv = qg[qi * H + h];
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
            out[(((size_t)g * rows + row) * Q + qi) * H + h] = {mix};
        }}
    }}
"""
    k = mx.fast.metal_kernel(name=f"ik_loopmsg_{blocks}_{queries}", input_names=[*srcs, "query", "scale"],
                             output_names=["out"], source=source)
    _K[key] = k
    return k


def batched_messages(blocks, partial_n, queries, nq, scale):
    """All groups' messages: queries [G * nq, H] -> [G, B, L, nq, H] FP32."""
    from omlx.patches.inkling2 import kernels as KN

    tg = KN._ATTN_RES_TG          # the stock kernel's threadgroup size (postmix sets 768)
    b, length, hidden = partial_n.shape
    rows = b * length
    groups = queries.shape[0] // nq
    return _kernel(len(blocks), nq)(
        inputs=[*[x.astype(mx.float32) for x in blocks], partial_n.astype(mx.float32), queries,
                mx.array([scale], dtype=mx.float32)],
        template=[("H", hidden), ("Q", nq), ("TG", tg)],
        grid=(rows * tg, groups, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(groups, b, length, nq, hidden)], output_dtypes=[mx.float32])[0]


def install(model) -> int:
    return install_text_model(model.model)


def install_text_model(tm) -> int:
    """Map each core layer's loop_message to its group; returns the number of groups."""
    from omlx.patches.inkling2 import model as M

    args = tm.args
    core = list(args.loop_core) if getattr(args, "loop_config", None) else []
    if not core or getattr(tm, "_ik_loopmsg", None) is not None:
        return 0
    qs, scales, nqs = [], set(), set()
    groups = {}
    for g, idx in enumerate(core):
        lm = tm.layers[idx].loop_message
        qs.append(lm.query.astype(mx.float32))
        scales.add(float(lm.scale))
        nqs.add(int(lm.query.shape[0]))
        groups[id(lm)] = g
    if len(scales) != 1 or len(nqs) != 1:
        log.warning("inkling-kernels: loop messages not batched (query shapes or scales differ)")
        return 0
    q = mx.concatenate(qs, axis=0)
    mx.eval(q)
    object.__setattr__(tm, "_ik_loopmsg", {"groups": groups, "query": q, "nq": nqs.pop(),
                                           "scale": scales.pop(), "n": len(core),
                                           "loop_down": [tm.layers[idx].loop_down for idx in core]})
    if not getattr(M.AttnResQuery, "_ik_loopmsg", False):
        orig = M.AttnResQuery.__call__
        tables = []

        def call(self, blocks, partial_n):
            _S["calls"] += 1
            if _S["on"] and mx.default_device() == mx.gpu:
                for t in tables:
                    g = t["groups"].get(id(self))
                    if g is None:
                        continue
                    b, length, _ = partial_n.shape
                    if b * length > ROWS_MAX:
                        break
                    c = _S["cache"]
                    if c is None or c[0] is not partial_n or c[1] is not t or c[2] != len(blocks):
                        out = batched_messages(blocks, partial_n, t["query"], t["nq"], t["scale"])
                        lowm = None
                        if loopmix._lowmb_kernel is not None and t["nq"] == 4:   # INKLING_LOOPMIX_SPLITM=2
                            if "wd_all" not in t:
                                t["wd_all"] = mx.contiguous(mx.concatenate(t["loop_down"], axis=0))
                                mx.eval(t["wd_all"])
                            lowm = loopmix.batched_lowm(out, t["wd_all"])
                            out = mx.concatenate([out, lowm.reshape(*out.shape[:4], -1)], axis=-1)
                        c = _S["cache"] = (partial_n, t, len(blocks), out)   # holds partial_n: no id reuse
                        _S["batched"] += 1
                    return c[3][g]
            return orig(self, blocks, partial_n)

        M.AttnResQuery.__call__ = call
        M.AttnResQuery._ik_loopmsg = True
        M.AttnResQuery._ik_tables = tables
    M.AttnResQuery._ik_tables.append(tm._ik_loopmsg)
    return len(core)
