"""Fused MLP-norm + router + top-k for Inkling 2 Mini (MLP half of ``Inkling2Layer._post``).

Stock chain into the experts (dependent steps):
    RMSNorm(mlp_norm) -> cast bf16 -> cast fp32 -> router matmul (fp32) -> route_topk -> experts
Here: ONE kernel (one 1024-thread threadgroup per row) computes the normalized
BF16 MLP input, the 128 router logits (BF16 router weights: exactly the FP32
values, see ``prepare``) and the top-k, then the fused expert kernels (moe.py)
run on its outputs: 3 dependent steps instead of 7.
"""

from __future__ import annotations

import mlx.core as mx

import moe

MAX_ROWS = 4
_TG = 1024

_SOURCE = """
    constexpr uint NSG = TG / 32;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const device float* yr = y + (size_t)row * H;

    // RMSNorm (fp32 weight values), rounded to BF16 like the stock .astype(h.dtype)
    threadgroup float red[NSG];
    float ss = 0.0f;
    for (uint i = tid; i < H; i += TG) { float v = yr[i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0; j < NSG; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / H + 1e-6f);
    threadgroup float xs[H];
    for (uint i = tid; i < H; i += TG) {
        bfloat b = bfloat((yr[i] * inv) * float(nw[i]));
        xs[i] = float(b);
        xn[(size_t)row * H + i] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // router logits: E / NSG experts per simdgroup, FP32 accumulation
    threadgroup float lg[E];
    for (uint e = sg; e < E; e += NSG) {
        const device bfloat* wr = rw + (size_t)e * H;
        float acc = 0.0f;
        for (uint i = lane * 4; i < H; i += 128) {
            bfloat4 wv = *(const device bfloat4*)(wr + i);
            acc += xs[i] * float(wv.x) + xs[i + 1] * float(wv.y) + xs[i + 2] * float(wv.z) + xs[i + 3] * float(wv.w);
        }
        acc = simd_sum(acc);
        if (lane == 0) lg[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;

    // top-k: verbatim kernels.route_topk (one simdgroup)
    constexpr uint PER = E / 32;
    float sc[PER];
    float key[PER];
    for (uint j = 0; j < PER; ++j) {
        uint e = lane + 32 * j;
        float s = 1.0f / (1.0f + metal::exp(-lg[e]));
        sc[j] = s;
        key[j] = s + bias[e];
    }
    float picked[K];
    uint chosen[K];
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {
        float best = -INFINITY;
        uint bj = 0;
        for (uint j = 0; j < PER; ++j) {
            if (key[j] > best) { best = key[j]; bj = j; }
        }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float s = (lane == win % 32) ? sc[win / 32] : 0.0f;
        s = simd_sum(s);
        if (lane == win % 32) key[win / 32] = -INFINITY;
        picked[k] = s;
        chosen[k] = win;
        total += s;
    }
    if (lane == 0) {
        float norm = consts[0] / (total + 1e-20f);
        for (uint k = 0; k < K; ++k) {
            inds[row * K + k] = chosen[k];
            weights[row * K + k] = picked[k] * norm;
        }
    }
"""

_LOGITS_SOURCE = """
    // one threadgroup per (row, block of EPT experts); every threadgroup recomputes the norm
    constexpr uint NSG = TG / 32;
    constexpr uint NB = E / EPT;
    uint row = threadgroup_position_in_grid.x / NB;
    uint blk = threadgroup_position_in_grid.x % NB;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const device float* yr = y + (size_t)row * H;
    threadgroup float red[NSG];
    float ss = 0.0f;
    for (uint i = tid; i < H; i += TG) { float v = yr[i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0; j < NSG; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / H + 1e-6f);
    threadgroup float xs[H];
    for (uint i = tid; i < H; i += TG) {
        bfloat b = bfloat((yr[i] * inv) * float(nw[i]));
        xs[i] = float(b);
        if (blk == 0) xn[(size_t)row * H + i] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = blk * EPT + sg; e < (blk + 1) * EPT; e += NSG) {
        const device bfloat* wr = rw + (size_t)e * H;
        float acc = 0.0f;
        for (uint i = lane * 4; i < H; i += 128) {
            bfloat4 wv = *(const device bfloat4*)(wr + i);
            acc += xs[i] * float(wv.x) + xs[i + 1] * float(wv.y) + xs[i + 2] * float(wv.z) + xs[i + 3] * float(wv.w);
        }
        acc = simd_sum(acc);
        if (lane == 0) logits[(size_t)row * E + e] = acc;
    }
"""
_logits_kernel = mx.fast.metal_kernel(
    name="inkling_mlpnorm_router_logits",
    input_names=["y", "nw", "rw"],
    output_names=["xn", "logits"],
    source=_LOGITS_SOURCE,
)
_EPT = 8
_LTG = 256

_kernel = mx.fast.metal_kernel(
    name="inkling_mlpnorm_route_topk",
    input_names=["y", "nw", "rw", "bias", "consts"],
    output_names=["xn", "inds", "weights"],
    source=_SOURCE,
)


def prepare(layer) -> bool:
    """BF16 copy of the router weight (only if exact) and the route scale, built eagerly."""
    mlp = layer.mlp
    w = mlp.router_weight
    w16 = w.astype(mx.bfloat16)
    if not mx.array_equal(w16.astype(mx.float32), w).item():
        return False
    consts = mx.array([float(mlp.route_scale)], dtype=mx.float32)
    bias = mlp.router_bias.astype(mx.float32)
    mx.eval(w16, consts, bias)
    object.__setattr__(layer, "_route_consts", (w16, bias, consts))
    return True


def fused_route(layer, y):
    """y: [B, L, H] FP32 MLP input (pre-norm). Returns (xn [L, H] bf16, inds [L, K], weights [L, K])."""
    b, length, h = y.shape
    w16, bias, consts = layer._route_consts
    e = w16.shape[0]
    k = layer.mlp.top_k
    return _kernel(
        inputs=[mx.contiguous(y.reshape(length, h).astype(mx.float32)), layer.mlp_norm.weight, w16, bias, consts],
        template=[("H", h), ("E", e), ("K", k), ("TG", _TG)],
        grid=(length * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(length, h), (length, k), (length, k)],
        output_dtypes=[mx.bfloat16, mx.uint32, mx.float32],
    )


def fused_route_split(layer, y):
    """Norm + router logits over E/8 threadgroups per row; top-k happens inside moe K1."""
    b, length, h = y.shape
    w16, bias, consts = layer._route_consts
    e = w16.shape[0]
    xn, logits = _logits_kernel(
        inputs=[mx.contiguous(y.reshape(length, h).astype(mx.float32)), layer.mlp_norm.weight, w16],
        template=[("H", h), ("E", e), ("EPT", _EPT), ("TG", _LTG)],
        grid=(length * (e // _EPT) * _LTG, 1, 1),
        threadgroup=(_LTG, 1, 1),
        output_shapes=[(length, h), (length, e)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return xn, logits, bias, consts


SPLIT = True


def _post_fused(self, out, gate, h, mlp_blocks, s2, s3, messages=None):
    from omlx.patches.inkling2 import kernels
    from omlx.patches.inkling2 import model as M

    if ("_route_consts" not in getattr(self, "__dict__", {}) or h.shape[1] > MAX_ROWS
            or h.dtype != mx.bfloat16 or not self.mlp.__dict__.get("_inkling_fused")):
        return _ORIG_POST(self, out, gate, h, mlp_blocks, s2, s3, messages)
    a = self.attn.output(out, gate)
    residual, s2 = kernels.short_conv(
        a, self.attn_conv, s2, self._conv_scale,
        residual=None if self.is_boundary else h, out_dtype=mx.float32,
    )
    y = self.mlp_input(mlp_blocks, M._unit_rms(residual))[:, :, 0]
    if messages is not None:
        y = M._mix_messages(
            y[None], messages[None, :, :, 3], self.loop_down[3:], self.loop_gain_forget[3:],
        ).squeeze(0)
    if SPLIT:
        xn, logits, bias, consts = fused_route_split(self, y)
        m = moe.fused_experts_routed(self.mlp.experts, xn, logits, bias, consts, self.mlp.top_k).reshape(h.shape)
    else:
        xn, inds, w = fused_route(self, y)
        m = moe.fused_experts(self.mlp.experts, xn, inds, w).reshape(h.shape)
    h, s3 = kernels.short_conv(m, self.mlp_conv, s3, self._conv_scale, residual=residual, dtype=h.dtype)
    return h, s2, s3


_ORIG_POST = None


def install_text_model(text_model) -> int:
    """Needs moe installed first (it marks the layers whose experts are fused)."""
    global _ORIG_POST
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None):
        return 0
    if _ORIG_POST is None:
        _ORIG_POST = M.Inkling2Layer._post
        M.Inkling2Layer._post = _post_fused
    return sum(prepare(l) for l in text_model.layers if l.mlp.__dict__.get("_inkling_fused"))


def install(model) -> int:
    return install_text_model(model.model)
