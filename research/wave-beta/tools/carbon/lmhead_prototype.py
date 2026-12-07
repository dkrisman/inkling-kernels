"""Column-major LM head + fused softcap/vocab-mask kernel for Inkling 2 MTP verify (INKLING_KERNELS=...,lmhead).

During row-exact MTP verify (`L = 2..4` rows), stock `logits_from_hidden(h)` runs:
  1. `row_exact_qmv` on `lm_head` (`[1, L, 2304] -> [1, L, 201024]`, 8-bit affine, group_size=64),
     where `rows_per_group = L` holds 44..56 FP32 accumulators/activations per thread and writes
     1.61 MB of intermediate BF16 logits to HBM;
  2. `_logit_tail_compiled`: reads back 1.61 MB BF16 + 0.80 MB FP32 `_vocab_bias`, computes
     `tanh(float(v) / cap) * cap + vocab_bias`, and writes 3.22 MB FP32 logits.

Here one column-major Kernel A2 (`TG = 160`, 144 active lanes x 16 channels = 2304, zero norm
prologue, zero prologue barrier, `RPT = 32` -> 6282 threadgroups):
  - skips the 30 trailing padded-vocab threadgroups (`row >= unpadded_vocab_size = 200058`)
    immediately without reading weights or activations;
  - holds the 16 input channels per lane in registers (`ushort` BF16 bits for `L <= 3`, `float`
    for `L = 4`) and walks `RPT` output rows (`JU = 2`), reading `lm_head` weights once;
  - rounds each row's dot to `bfloat` (matching `lm_head`'s BF16 output rounding), applies
    `metal::precise::tanh(raw / cap) * cap` and `row < UNPADDED ? ... : -INFINITY` in registers,
    and writes the final FP32 logits directly.

Each row `l`'s arithmetic depends only on `h[:, l, :]`, so narrowed verify blocks remain
bit-identical to plain narrower blocks (`test_depthgate.py`).
"""

from __future__ import annotations

import os

import mlx.core as mx

from preproj import _A2_DEFS

RPT = int(os.environ.get("INKLING_LMHEAD_RPT", "32"))
JU = int(os.environ.get("INKLING_LMHEAD_JU", "2"))
MIN_ROWS = int(os.environ.get("INKLING_LMHEAD_MIN", "2"))
MAX_ROWS = int(os.environ.get("INKLING_LMHEAD_MAX", "4"))
_X_MODE = os.environ.get("INKLING_LMHEAD_X", "auto")
ENABLED = os.environ.get("INKLING_LMHEAD_A2", "1") != "0"

_SRC = """
    constexpr uint NB = H / 16;
    constexpr uint NSG = TG / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    if (UNPADDED > 0 && row0 >= UNPADDED) {
        for (uint i = tid; i < RPT * L; i += TG) {
            const uint j = i / L, l = i % L;
            const uint row = row0 + j;
            if (row < NROWS) out[(size_t)l * NROWS + row] = -INFINITY;
        }
        return;
    }
    const bool on = tid < NB;
    const uint c0 = min(tid, NB - 1) * 16;
    threadgroup float part[RPT][L][NSG];
    XT x[L][16];
    float xsum[L];
    for (uint l = 0; l < L; ++l) {
        const device bfloat4* s4 = (const device bfloat4*)(h + (size_t)l * H + c0);
        float s = 0.0f;
        for (uint u = 0; u < 4; ++u) {
            const bfloat4 v4 = s4[u];
            for (uint t = 0; t < 4; ++t) {
                const bfloat vb = v4[t];
                s += float(vb);
                x[l][4 * u + t] = XSTORE(vb);
            }
        }
        xsum[l] = s;
    }
    for (uint j = 0; j < RPT; j += JU) {
        uint4 qj[JU];
        float scj[JU], bij[JU];
        for (uint u = 0; u < JU; ++u) {
            const uint row = min(row0 + j + u, (uint)NROWS - 1);
            qj[u] = ((const device uint4*)(w + (size_t)row * (H / 4)))[c0 / 16];
            scj[u] = float(ws[(size_t)row * (H / 64) + c0 / 64]);
            bij[u] = float(wb[(size_t)row * (H / 64) + c0 / 64]);
        }
        for (uint u = 0; u < JU; ++u) {
            float d[L];
            for (uint l = 0; l < L; ++l) d[l] = 0.0f;
            for (uint k = 0; k < 4; ++k) {
                const uint q = qj[u][k];
                for (uint bb = 0; bb < 4; ++bb) {
                    const float f = float((q >> (8 * bb)) & 0xff);
                    for (uint l = 0; l < L; ++l) d[l] += XLOAD(x[l][4 * k + bb]) * f;
                }
            }
            for (uint l = 0; l < L; ++l) {
                float v = on ? scj[u] * (d[l] * XUNSCALE) + bij[u] * xsum[l] : 0.0f;
                v = simd_sum(v);
                if (lane == 0) part[j + u][l][sg] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cap = consts[0];
    for (uint i = tid; i < RPT * L; i += TG) {
        const uint j = i / L, l = i % L;
        const uint row = row0 + j;
        if (row < NROWS) {
            if (UNPADDED > 0 && row >= UNPADDED) {
                out[(size_t)l * NROWS + row] = -INFINITY;
            } else {
                float t = 0.0f;
                for (uint s = 0; s < NSG; ++s) t += part[j][l][s];
                float raw = float(bfloat(t));
                if (HAS_CAP) raw = metal::precise::tanh(raw / cap) * cap;
                out[(size_t)l * NROWS + row] = raw;
            }
        }
    }
"""

_KERNELS = {}


def _kernel(length: int):
    x = (0 if length >= 4 else 1) if _X_MODE == "auto" else int(_X_MODE)
    k = _KERNELS.get(x)
    if k is None:
        k = _KERNELS[x] = mx.fast.metal_kernel(
            name=f"ik_lmhead_a2_{x}",
            input_names=["h", "w", "ws", "wb", "consts"],
            output_names=["out"],
            source=_SRC,
            header=f"#define XMODE {x}\n" + _A2_DEFS[x],
        )
    return k


def supported_head(model, h: mx.array) -> bool:
    import mlx.nn as nn
    p = getattr(model, "lm_head", None)
    if p is None or h.ndim != 3 or h.shape[0] != 1 or h.dtype != mx.bfloat16:
        return False
    length, hidden = int(h.shape[1]), int(h.shape[2])
    return (
        ENABLED
        and MIN_ROWS <= length <= MAX_ROWS
        and hidden % 64 == 0
        and type(p) is nn.QuantizedLinear
        and p.bits == 8
        and p.group_size == 64
        and getattr(p, "mode", "affine") == "affine"
        and "bias" not in p
        and RPT % JU == 0
    )


def fused_logits_from_hidden(model, h: mx.array) -> mx.array:
    p = model.lm_head
    _, length, hidden = h.shape
    nrows = int(p.weight.shape[0])
    cap = float(model._softcap or 0.0)
    unpadded = int(getattr(model.args.text, "unpadded_vocab_size", 0) or 0)
    if unpadded >= nrows:
        unpadded = 0
    consts = model.__dict__.get("_ik_lmhead_consts")
    if consts is None or consts[0] != cap:
        arr = mx.array([cap if cap > 0 else 1.0], dtype=mx.float32)
        mx.eval(arr)
        consts = (cap, arr)
        object.__setattr__(model, "_ik_lmhead_consts", consts)
    tg = -(-(hidden // 16) // 32) * 32
    ntg = -(-nrows // RPT)
    return _kernel(length)(
        inputs=[h, p.weight, p.scales, p.biases, consts[1]],
        template=[
            ("L", length),
            ("H", hidden),
            ("NROWS", nrows),
            ("TG", tg),
            ("RPT", RPT),
            ("JU", JU),
            ("UNPADDED", unpadded),
            ("HAS_CAP", int(cap > 0.0)),
        ],
        grid=(ntg * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(1, length, nrows)],
        output_dtypes=[mx.float32],
    )[0]


_ORIG = None


def install_text_model(text_model) -> int:
    global _ORIG
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None):
        return 0
    if _ORIG is None:
        _ORIG = M.Model.logits_from_hidden

        def logits_from_hidden(self, h):
            if supported_head(self, h):
                return fused_logits_from_hidden(self, h)
            return _ORIG(self, h)

        M.Model.logits_from_hidden = logits_from_hidden
    return 1


def install(model) -> int:
    return install_text_model(model.model)
