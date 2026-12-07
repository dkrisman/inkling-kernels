"""Fused attention output stage for Inkling 2 (start of ``Inkling2Layer._post``).

Stock, per layer visit:
    a = bf16(float(out) * sigmoid(float(gate)))      # compiled elementwise
    o = o_proj(a)                                     # 8-bit qmv, BF16 out
    residual, s2 = short_conv(o, attn_conv, s2, scale, residual=h | None, out_dtype=fp32)
Three dependent steps; here ONE kernel. Each threadgroup recomputes the gated
input (3072 values, in threadgroup memory) and owns 32 output channels; the
depthwise conv and residual add only need each channel's own history, so they
run as the qmv epilogue (lane 0 of the simdgroup that produced the channel),
statement by statement as ``kernels.short_conv``.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

MAX_ROWS = 4
_TG = 256

_SOURCE = """
    constexpr uint NSG = TG / 32;
    constexpr uint RPS = 4;
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    // gated attention output in BF16 (stock: compiled astype/sigmoid/multiply/astype)
    threadgroup bfloat xs[L][IN];
    for (uint l = 0; l < L; ++l)
        for (uint i = tid; i < IN; i += TG) {
            float g = float(gate[(size_t)l * IN + i]);
            float sgm = 1.0f / (1.0f + metal::precise::exp(-g));
            xs[l][i] = bfloat(float(att[(size_t)l * IN + i]) * sgm);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = tg * (NSG * RPS) + sg * RPS;
    float acc[RPS][L];
    for (uint j = 0; j < RPS; ++j) for (uint l = 0; l < L; ++l) acc[j][l] = 0.0f;
    for (uint v4 = lane; v4 < IN / 16; v4 += 32) {
        uint e = v4 * 16;
        float xv16[L][16];
        float xsum[L];
        for (uint l = 0; l < L; ++l) {
            xsum[l] = 0.0f;
            for (uint t = 0; t < 16; ++t) { xv16[l][t] = float(xs[l][e + t]); xsum[l] += xv16[l][t]; }
        }
        for (uint j = 0; j < RPS; ++j) {
            uint row = r0 + j;
            uint4 q4 = ((const device uint4*)(w + (size_t)row * (IN / 4)))[v4];
            float sc = float(ws[(size_t)row * (IN / 64) + v4 / 4]);
            float bi = float(wb[(size_t)row * (IN / 64) + v4 / 4]);
            uint qq[4] = {q4.x, q4.y, q4.z, q4.w};
            for (uint l = 0; l < L; ++l) {
                float d = 0.0f;
                for (uint u = 0; u < 4; ++u) {
                    uint q = qq[u];
                    d += xv16[l][4*u] * float(q & 0xff) + xv16[l][4*u+1] * float((q >> 8) & 0xff)
                       + xv16[l][4*u+2] * float((q >> 16) & 0xff) + xv16[l][4*u+3] * float(q >> 24);
                }
                acc[j][l] += sc * d + bi * xsum[l];
            }
        }
    }
    for (uint j = 0; j < RPS; ++j) {
        uint ch = r0 + j;
        float o[L];
        for (uint l = 0; l < L; ++l) o[l] = float(bfloat(simd_sum(acc[j][l])));   // o_proj output (BF16)
        if (lane != 0) continue;
        // short conv over [state(KC-1), o rows] for channel ch, as kernels.short_conv
        float win[KC - 1 + L];
        for (int t = 0; t < KC - 1; ++t) { win[t] = st[t * C + ch]; xp[t * C + ch] = win[t]; }
        for (uint l = 0; l < L; ++l) { win[KC - 1 + l] = o[l]; xp[(KC - 1 + l) * C + ch] = o[l]; }
        const device bfloat* cw = conv_w + ch * KC;
        for (uint l = 0; l < L; ++l) {
            float a = float(cw[0]) * win[l];
            for (int t = 1; t < KC; ++t) {
                const float tap = float(cw[t]);
                const float term = tap * win[l + t];
                a = a + term;
            }
            const float conv = float(bfloat(a));
            const float res = conv + win[KC - 1 + l];
            const float oo = res * consts[0];
            float v = float(bfloat(oo));
            if (HAS_RES) v = float(resid[(size_t)l * C + ch]) + v;
            out[(size_t)l * C + ch] = v;
        }
    }
"""

_kernel = mx.fast.metal_kernel(
    name="inkling_attn_out_conv",
    input_names=["att", "gate", "w", "ws", "wb", "conv_w", "st", "resid", "consts"],
    output_names=["out", "xp"],
    source=_SOURCE,
)


def supported(layer, rows: int, dtype) -> bool:
    p = layer.attn.o_proj
    return (rows <= MAX_ROWS and dtype == mx.bfloat16 and type(p) is nn.QuantizedLinear and p.bits == 8
            and p.group_size == 64 and getattr(p, "mode", "affine") == "affine"
            and p.weight.shape[0] % 32 == 0 and layer.attn_conv.dtype == mx.bfloat16
            and "_postproj_consts" in layer.__dict__)


def prepare(layer) -> None:
    consts = mx.array([layer._conv_scale], dtype=mx.float32)
    mx.eval(consts)
    object.__setattr__(layer, "_postproj_consts", consts)


def fused_attn_out(layer, out, gate, h, s2):
    """out: [B, Hq, L, D] attention output; gate: [B, L, Hq*D]; h: residual [B, L, C] or None.
    Returns (residual FP32 [B, L, C], padded conv window [B, KC-1+L, C])."""
    p = layer.attn.o_proj
    b, hq, length, d = out.shape
    c = p.weight.shape[0]
    n_in = hq * d
    kc = layer._conv_k
    att = mx.contiguous(out.transpose(0, 2, 1, 3).reshape(length, n_in))
    has_res = h is not None
    res = mx.contiguous(h.reshape(length, c)) if has_res else att  # bound but unread without residual
    o, xp = _kernel(
        inputs=[att, mx.contiguous(gate.reshape(length, n_in)), p.weight, p.scales, p.biases,
                layer.attn_conv, mx.contiguous(s2.reshape(-1, c)), res, layer._postproj_consts],
        template=[("L", length), ("IN", n_in), ("C", c), ("KC", kc), ("TG", _TG), ("HAS_RES", has_res)],
        grid=((c // 32) * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(length, c), (kc - 1 + length, c)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return o.reshape(b, length, c), xp.reshape(b, -1, c)


def _post_fused(self, out, gate, h, mlp_blocks, s2, s3, messages=None):
    from omlx.patches.inkling2 import kernels
    from omlx.patches.inkling2 import model as M

    if not supported(self, h.shape[1], h.dtype):
        return _ORIG_POST(self, out, gate, h, mlp_blocks, s2, s3, messages)
    residual, s2 = fused_attn_out(self, out, gate, None if self.is_boundary else h, s2)
    y = self.mlp_input(mlp_blocks, M._unit_rms(residual))[:, :, 0]
    if messages is not None:
        y = M._mix_messages(
            y[None],
            messages[None, :, :, 3],
            self.loop_down[3:],
            self.loop_gain_forget[3:],
        ).squeeze(0)
    m = self.mlp(M._norm(self.mlp_norm, y).astype(h.dtype))
    h, s3 = kernels.short_conv(m, self.mlp_conv, s3, self._conv_scale, residual=residual, dtype=h.dtype)
    return h, s2, s3


_ORIG_POST = None


def install_text_model(text_model) -> int:
    global _ORIG_POST
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None):
        return 0
    if _ORIG_POST is None:
        _ORIG_POST = M.Inkling2Layer._post
        M.Inkling2Layer._post = _post_fused
    n = 0
    for layer in text_model.layers:
        prepare(layer)
        n += supported(layer, 1, mx.bfloat16)
    return n


def install(model) -> int:
    return install_text_model(model.model)
