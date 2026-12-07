"""Fused full-attention input stage for Inkling 2 (``Inkling2Layer._pre`` of layers 5/11/17/23).

For a full-attention visit with at most MAX_ROWS rows this replaces, after the
attention-residual mix (3 queries) and the loop controllers:

  3x RMSNorm (q/k/v input norms) + casts, q_proj / k_proj / v_proj (8-bit qmv, row-exact per
  call), 2x dynamic conv (k, v), 3x l2-clip (q, k, r), unit RMS of v, log-scaling tau of q and r,
  r @ rel_proj                                                              (~20 dispatches)

with two kernels, as preproj.py does for sliding visits:

  A  RMSNorm + 8-bit qmv over the three projections concatenated at install
     [q_proj | k_proj | v_proj], each padded with zero rows to a multiple of 64 (segment
     boundaries on threadgroups of up to 64 rows),
     each segment with its own input and norm weight (preproj's kernel A, generalised)
  B  per-head epilogues: q clip x tau; k and v dynamic convs (per-token taps from the
     projection) then clip / unit RMS; r clip x tau and the relative bias matmul

Rounding points follow the stock ops (kernels.dynamic_conv statement by statement, clips and
norms in FP32 with BF16 results, tau applied to the BF16 clip output and rounded again).
"""

from __future__ import annotations

import os

import mlx.core as mx

import preproj


def _LW(layer):
    """Loop-controller weights (down, gain_forget) in loopmix's kernel layout when loopmix converted
    them (kept beside the originals, which oMLX's own loop path reads, 0.8.4 and 0.8.5), else the originals."""
    w = layer.__dict__.get("_ik_loop")
    return w if w is not None else (layer.loop_down, layer.loop_gain_forget)

MAX_ROWS = int(__import__("os").environ.get("INKLING_FULLPROJ_ROWS", __import__("os").environ.get("INKLING_WIDE_ROWS", "16")))
_TG = 256

_A_SOURCE = preproj._PROJ_SOURCE.replace(
    "const device float* src = (row_base >= C0 && row_base < C1) ? xk : ((row_base >= C1 && row_base < C2) ? xv : xq);",
    "const bool sk = row_base >= C0 && row_base < C1, sv = row_base >= C1 && row_base < C2;\n"
    "    const device float* src = sk ? xk : (sv ? xv : xq);\n"
    "    const device bfloat* nwp = sk ? nwk : (sv ? nwv : nw);",
).replace("float(nw[i])", "float(nwp[i])").replace("@WPF@", os.environ.get("INKLING_FULLPROJ_WPF", "0"))
assert "nwp" in _A_SOURCE and "float(nwp[i])" in _A_SOURCE

# Kernel A2 for the full-attention projections (INKLING_FULLPROJ_A2=N: blocks of N..4 rows):
# preproj's column-major kernel A2 with each segment's own norm weight (FP32 copies, float4 loads).
_SRC_LINE = "const device float* src = (row0 >= C0 && row0 < C1) ? xk : ((row0 >= C1 && row0 < C2) ? xv : xq);"
_NW_LINE = "const device float4* n4 = (const device float4*)(nw + c0);"
assert preproj._PROJ2_SOURCE.count(_SRC_LINE) == 1 and preproj._PROJ2_SOURCE.count(_NW_LINE) == 1
_A2_SOURCE = preproj._PROJ2_SOURCE.replace(
    _SRC_LINE,
    "const bool sk = row0 >= C0 && row0 < C1, sv = row0 >= C1 && row0 < C2;\n"
    "    const device float* src = sk ? xk : (sv ? xv : xq);\n"
    "    const device float* nwp = sk ? nwk : (sv ? nwv : nw);",
).replace(_NW_LINE, "const device float4* n4 = (const device float4*)(nwp + c0);")
A2_MIN = int(os.environ.get("INKLING_FULLPROJ_A2", "0"))       # smallest block on kernel A2 (0: off)
_PROJ2 = {}


def _proj2(length: int):
    if length > preproj.A_ROWS:
        x = 0 if (preproj.A2_WIDE_X == 1 and length > 6) else preproj.A2_WIDE_X   # see preproj
    else:
        x = (0 if length >= 4 else 1) if preproj._A2_X == "auto" else int(preproj._A2_X)
    k = _PROJ2.get(x)
    if k is None:
        k = _PROJ2[x] = mx.fast.metal_kernel(
            name=f"inkling_full_proj_cm{x}", input_names=["xq", "xk", "xv", "nw", "nwk", "nwv", "w", "ws", "wb"],
            output_names=["y"], source=_A2_SOURCE, header="#define XMODE %d\n" % x + preproj._A2_DEFS[x])
    return k


_B_SOURCE = """
    // Kernel B (full attention): per-head epilogues on y [L, NROWS] (BF16).
    constexpr uint NSG = TG / 32;
    constexpr int P = KC - 1;
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int seg; uint unit; uint row0;
    if (tg < HQ)              { seg = 0; unit = tg;              row0 = unit * D; }
    else if (tg < HQ + HKV)   { seg = 1; unit = tg - HQ;         row0 = KR0 + unit * D; }
    else if (tg < HQ + 2*HKV) { seg = 2; unit = tg - HQ - HKV;   row0 = VR0 + unit * D; }
    else                      { seg = 3; unit = tg - HQ - 2*HKV; row0 = RR0 + unit * DR; }
    const float qk_clip = consts[0], r_clip = consts[1], cscale = consts[2];

    threadgroup float ys[L][D];
    uint n = (seg == 3) ? DR : D;
    for (uint l = 0; l < L; ++l)
        for (uint i = tid; i < n; i += TG) ys[l][i] = float(y[(size_t)l * NROWS + row0 + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (seg == 1 || seg == 2) {
        // dynamic conv (kernels._DYNAMIC_CONV_SOURCE): taps static_w[lag] + dyn[head, lag]
        if (tid < D) {
            const uint ch = unit * D + tid;
            const device bfloat* sw = (seg == 1) ? kstat : vstat;
            const device float* st = (seg == 1) ? kst : vst;
            device float* xp = (seg == 1) ? kxp : vxp;
            const uint tap0 = ((seg == 1) ? KR0 : VR0) + DKV + unit * KC;
            float win[P + L];
            for (int j = 0; j < P; ++j) { win[j] = st[j * DKV + ch]; xp[j * DKV + ch] = win[j]; }
            for (uint l = 0; l < L; ++l) { win[P + l] = ys[l][tid]; xp[(P + l) * DKV + ch] = win[P + l]; }
            for (uint l = 0; l < L; ++l) {
                const int yy = P + (int)l;
                float acc = 0.0f;
                for (int lag = 0; lag < KC; ++lag) {
                    const float swv = float(sw[lag * DKV + ch]);
                    const float tap = swv + float(y[(size_t)l * NROWS + tap0 + lag]);
                    const float term = win[yy - lag] * tap;
                    acc = lag == 0 ? term : acc + term;
                }
                const float res = acc + win[yy];
                const float o = res * cscale;
                ys[l][tid] = float(bfloat(o));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup bfloat rq[L][DR];
    for (uint l = sg; l < L; l += NSG) {   // one simdgroup per row (more rows: loop)
        float ssum = 0.0f;
        float vals[D / 32];
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            float x = 0.0f;
            if (i < n) {
                x = ys[l][i];
                if (seg == 0) x *= float(qscale[unit * D + i]);
                if (seg == 3) x *= float(rscale[unit * DR + i]);
            }
            vals[k] = x;
            ssum += x * x;
        }
        ssum = simd_sum(ssum);
        float f;
        if (seg == 2) f = metal::precise::rsqrt(ssum / D + 1e-6f);
        else          f = min(((seg == 3) ? r_clip : qk_clip) / (metal::precise::sqrt(ssum) + 1e-6f), 1.0f);
        const float tl = tau[l];
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            if (i >= n) continue;
            bfloat o = bfloat(vals[k] * f);
            if (seg == 0 || seg == 3) o = bfloat(float(o) * tl);
            if (seg == 0) q_out[((size_t)l * HQ + unit) * D + i] = o;
            else if (seg == 1) k_out[((size_t)l * HKV + unit) * D + i] = o;
            else if (seg == 2) v_out[((size_t)l * HKV + unit) * D + i] = o;
            else rq[l][i] = o;
        }
    }
    if (seg != 3) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint l = 0; l < L; ++l)
        for (uint j = tid; j < R; j += TG) {
            float a = 0.0f;
            for (uint i = 0; i < DR; ++i) a += float(rq[l][i]) * float(relp[i * R + j]);
            rel_out[((size_t)l * HQ + unit) * R + j] = bfloat(a);
        }
"""

_proj = mx.fast.metal_kernel(name="inkling_full_proj",
                             input_names=["xq", "xk", "xv", "nw", "nwk", "nwv", "w", "ws", "wb"],
                             output_names=["y"], source=_A_SOURCE)
_epi = mx.fast.metal_kernel(name="inkling_full_epilogue",
                            input_names=["y", "kstat", "vstat", "kst", "vst", "qscale", "rscale", "relp",
                                         "consts", "tau"],
                            output_names=["q_out", "k_out", "v_out", "rel_out", "kxp", "vxp"],
                            source=_B_SOURCE)


def supported(layer, rows: int, dtype) -> bool:
    rpt = preproj._ATG // 32 * preproj._RPS
    return (64 % rpt == 0 and "_fullproj" in getattr(layer, "__dict__", {}) and rows <= MAX_ROWS and dtype == mx.bfloat16)


def _eligible_layer(layer) -> bool:
    import mlx.nn as nn
    a = layer.attn
    if a.sliding or layer.layer_idx == 0:
        return False
    ps = (a.q_proj, a.k_proj, a.v_proj)
    return (all(type(p) is nn.QuantizedLinear and p.bits == 8 and p.group_size == 64
                and getattr(p, "mode", "affine") == "affine" and "bias" not in p for p in ps)
            and a.head_dim == 128 and a.conv_k == 4 and a.k_proj.weight.shape[0] % 32 == 0
            and a.v_proj.weight.shape[0] % 32 == 0)


def prepare(layer) -> None:
    """Concatenated projection weights and constants, built eagerly on the model's thread."""
    a = layer.attn
    # each segment padded to a multiple of 64 rows, so kernel A threadgroups of up to 64 rows
    # never straddle two inputs
    def padded(m, name):
        x = getattr(m, name)
        pad = -x.shape[0] % 64
        return [x, mx.zeros((pad, x.shape[1]), dtype=x.dtype)] if pad else [x]
    def cat(name):
        return mx.concatenate(padded(a.q_proj, name) + padded(a.k_proj, name) + padded(a.v_proj, name), axis=0)
    nq = a.q_proj.weight.shape[0]
    w, ws, wb = cat("weight"), cat("scales"), cat("biases")
    consts = mx.array([a._qk_clip.item(), a._r_clip.item(), a._dconv_scale], dtype=mx.float32)
    for norm in (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm):
        assert norm.weight.dtype == mx.bfloat16
    nw32 = [n.weight.astype(mx.float32) for n in (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)]
    mx.eval(w, ws, wb, consts, *nw32)
    up = lambda n: n + (-n % 64)
    c0 = up(nq)
    c1 = c0 + up(a.k_proj.weight.shape[0])
    c2 = c1 + up(a.v_proj.weight.shape[0])
    assert w.shape[0] == c2
    object.__setattr__(layer, "_fullproj", dict(w=w, ws=ws, wb=wb, consts=consts, c0=c0, c1=c1, c2=c2, nq=nq, nw32=nw32))


def project_rows(layer, xq, xk, xv, seq_rows: int | None = None):
    """Kernel A2 / A over all rows (row-wise: each row's values do not depend on the others, but kernel
    A2 and kernel A differ in rare one-ulp flips). seq_rows (shared forward): the rows are blocks of
    seq_rows rows, and every chunk runs the kernel a block of seq_rows rows would run alone."""
    a = layer.attn
    P = layer._fullproj
    b, length, hidden = xq.shape
    nrows = P["c2"]
    f32 = lambda x: x if x.dtype == mx.float32 else x.astype(mx.float32)
    common = [("L", length), ("H", hidden), ("NROWS", nrows), ("TG", _TG),
              ("C0", P["c0"]), ("C1", P["c1"]), ("C2", P["c2"])]
    def proj(xq, xk, xv):
        n = xq.shape[1]
        kind = n if seq_rows is None else seq_rows
        if A2_MIN and kind >= A2_MIN and hidden % 64 == 0 and 64 % preproj.A2_RPT == 0:
            tg2 = -(-(hidden // 16) // 32) * 32
            return _proj2(n)(
                inputs=[f32(xq), f32(xk), f32(xv), *P["nw32"], P["w"], P["ws"], P["wb"]],
                template=[("L", n), ("H", hidden), ("NROWS", nrows), ("TG", tg2), ("RPT", preproj.A2_RPT),
                          ("JU", preproj.a2_ju(n)), ("C0", P["c0"]), ("C1", P["c1"]), ("C2", P["c2"])],
                grid=(nrows // preproj.A2_RPT * tg2, 1, 1), threadgroup=(tg2, 1, 1),
                output_shapes=[(b, n, nrows)], output_dtypes=[mx.bfloat16])[0]
        return _proj(
            inputs=[f32(xq), f32(xk), f32(xv), layer.q_input_norm.weight, layer.k_input_norm.weight,
                    layer.v_input_norm.weight, P["w"], P["ws"], P["wb"]],
            template=[("L", n)] + common[1:3] + [("TG", preproj._ATG), ("RPS", preproj._RPS)] + common[4:],
            grid=(nrows // (preproj._ATG // 32 * preproj._RPS) * preproj._ATG, 1, 1),
            threadgroup=(preproj._ATG, 1, 1),
            output_shapes=[(b, n, nrows)], output_dtypes=[mx.bfloat16])[0]
    a2 = bool(A2_MIN and hidden % 64 == 0 and 64 % preproj.A2_RPT == 0)
    if seq_rows is not None:
        a2 = a2 and seq_rows >= A2_MIN
    one = length <= preproj.A_ROWS or (a2 and length <= preproj.A2_WIDE and length >= A2_MIN)
    return proj(xq, xk, xv) if one else mx.concatenate(
        [proj(xq[:, i:i + n], xk[:, i:i + n], xv[:, i:i + n]) for i, n in preproj.row_chunks(length, a2)], axis=1)


def epilogue(layer, y, ks, vs, tau):
    """Kernel B' for one request's rows y [1, L, NROWS]: convs from its states, clips, tau, rel.
    Returns project()'s outputs."""
    a = layer.attn
    P = layer._fullproj
    b, length, _ = y.shape
    hidden = int(a.o_proj.weight.shape[0])      # o_proj maps the heads back to the hidden size
    hq, hkv, d, dr = a.n_heads, a.n_kv, a.head_dim, a.d_rel
    r = a.rel_extent
    q_end, r_end, gate_end = a._cuts          # q | r | gate | sink within q_proj
    nrows = P["c2"]
    common = [("L", length), ("H", hidden), ("NROWS", nrows), ("TG", _TG),
              ("C0", P["c0"]), ("C1", P["c1"]), ("C2", P["c2"])]
    tau_v = mx.ones((length,), dtype=mx.float32) if tau is None else tau.reshape(-1).astype(mx.float32)
    q, k, v, rel, kxp, vxp = _epi(
        inputs=[y, a.k_static, a.v_static, ks, vs, a.q_scale, a.r_scale, a.rel_proj, P["consts"], tau_v],
        template=common[:3] + [("TG", preproj._BTG)] + common[4:] + [
            ("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr), ("R", r), ("DKV", a.dkv),
            ("KC", a.conv_k), ("KR0", P["c0"]), ("VR0", P["c1"]), ("RR0", q_end)],
        grid=((2 * hq + 2 * hkv) * preproj._BTG, 1, 1), threadgroup=(preproj._BTG, 1, 1),
        output_shapes=[(b, length, hq, d), (b, length, hkv, d), (b, length, hkv, d), (b, length, hq, r),
                       (b, a.conv_k - 1 + length, a.dkv), (b, a.conv_k - 1 + length, a.dkv)],
        output_dtypes=[mx.bfloat16] * 4 + [mx.float32] * 2)
    gate = y[..., r_end:gate_end]
    sink = y[..., gate_end:P["nq"]]
    return (q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3),
            rel, gate, sink, kxp, vxp)


def fused_project(layer, xq, xk, xv, ks, vs, tau):
    """xq/xk/xv: [1, L, H] FP32 pre-norm inputs. Returns project()'s outputs."""
    return epilogue(layer, project_rows(layer, xq, xk, xv), ks, vs, tau)


_PREV_PRE = None
ENABLED = True
# INKLING_FULLPROJ_PROBE=skipmix: full-attention loop visits skip the loop-message mix (timing bound
# for fusing it; the values are wrong)
_PROBE_SKIPMIX = os.environ.get("INKLING_FULLPROJ_PROBE") == "skipmix"


def _pre_full(self, h, blocks, ks, vs, tau=None, messages=None):
    from omlx.patches.inkling2 import model as M

    if not (ENABLED and supported(self, h.shape[1], h.dtype) and h.shape[0] == 1
            and all(x.dtype == mx.float32 for x in blocks)):
        return _PREV_PRE(self, h, blocks, ks, vs, tau, messages)
    q_in = self.attn_input
    if "_rms_scale" in getattr(q_in, "__dict__", {}):   # attnres installed
        mixed, h_n = __import__("attnres").attn_res_rms(blocks, h, q_in.query, q_in._rms_scale)
    else:
        h_n = M._unit_rms(h.astype(mx.float32))
        mixed = self.attn_input(blocks, h_n)
    xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]
    if messages is not None and _PROBE_SKIPMIX:   # timing probe only: wrong values
        return (*fused_project(self, xq, xk, xv, ks, vs, tau), h_n)
    if messages is not None:
        xq, xk, xv = M._mix_messages(
            mx.stack([xq, xk, xv]),
            messages[:, :, :3].transpose(2, 0, 1, 3),
            _LW(self)[0][:3],
            _LW(self)[1][:3],
        )
    return (*fused_project(self, xq, xk, xv, ks, vs, tau), h_n)


def install_text_model(text_model) -> int:
    """Route full-attention ``_pre`` through the fused stage (looped checkpoints only)."""
    global _PREV_PRE
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None) or os.environ.get("INKLING_FULLPROJ") == "0":
        return 0
    n = 0
    for layer in text_model.layers:
        if _eligible_layer(layer):
            prepare(layer)
            n += 1
    if _PREV_PRE is None:
        _PREV_PRE = M.Inkling2Layer._pre
        M.Inkling2Layer._pre = _pre_full
    return n


def install(model) -> int:
    return install_text_model(model.model)
