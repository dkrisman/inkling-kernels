"""Sliding-visit attention with its layout and window append folded into the input stage
(``Inkling2Layer.__call__`` for row-exact MTP verify visits of sliding layers).

Live path per sliding visit (preproj + vattn):

  kernel A (norm + in_proj) -> kernel B (per-head epilogues: q, k, v, rel)
    -> windows.append (two SliceUpdates)  ||  vattn layout kernel (mask, q, sinks)
    -> MLX SDPA (rows as heads)

Here kernel B writes what SDPA reads directly:
  - q in vattn's rows-as-heads layout [1, HQ*L, 1, D] and the per-(head, row) sinks,
  - the additive mask [1, HQ*L, 1, S] (relative bias, causal limit, window) in place of rel,
  - the new keys and values straight into the window buffers at [n, n + L) (in place: the
    buffers are kernel inputs, so the published state views are made to depend on its output).
so a sliding visit is kernel A -> kernel B -> SDPA. Same values as the live path bit for bit
(same SDPA call on the same q, mask, sinks and keys).

Falls back to the stock call for anything else (re-cut of the window buffer, padding, prefill,
full-attention layers).
"""

from __future__ import annotations

import os

import mlx.core as mx

import preproj

_BTG = preproj._BTG
_EPI2_SP = int(os.environ.get("INKLING_ATTNFUSE_EPI2_SP", "0"))   # >0: parallel row-shared seg 3 splits (2, 4, 8)
_EPI2_TG = int(os.environ.get("INKLING_ATTNFUSE_EPI2_TG", str(_BTG)))
_ATTN = os.environ.get("INKLING_ATTNFUSE_ATTN", "sdpa")   # sdpa | gqa (gqattn.py) | omlx (oMLX sdpa_decode)
HOST_DIET = os.environ.get("INKLING_HOST_DIET", "0") == "1"
ENABLED = True
STATS = {"fast": 0, "fallback": 0}
_WIN = None
_MOD_M = None
_ROW_EXACT = None
_SDPA_DECODE = None
_GQA_ATTN = None
_MIXA_MOD = None
_MIXA_ON = False
_MAX_LEN = 16


def _init_diet():
    global _WIN, _MOD_M, _ROW_EXACT, _SDPA_DECODE, _GQA_ATTN, _MIXA_MOD, _MIXA_ON, _MAX_LEN
    if _WIN is None:
        from omlx.patches.inkling2 import cache as windows
        from omlx.patches.inkling2 import model as M
        from omlx.patches.qwen35_verify_qmm import is_row_exact_armed
        _WIN, _MOD_M, _ROW_EXACT = windows, M, is_row_exact_armed
        _MAX_LEN = min(preproj.MAX_ROWS, M._COMPILED_MAX_TOKENS)
    if _ATTN == "omlx" and _SDPA_DECODE is None:
        from omlx.custom_kernels.attention.fast import sdpa_decode
        _SDPA_DECODE = sdpa_decode
    elif _ATTN == "gqa" and _GQA_ATTN is None:
        import gqattn
        _GQA_ATTN = gqattn.attention
    if _MIXA_MOD is None:
        try:
            import mixa
            _MIXA_MOD = mixa
            _MIXA_ON = bool(mixa.ENABLED)
        except Exception:
            _MIXA_ON = False

_SRC = """
    // Kernel B': per-head epilogues on y [L, NROWS] (BF16), writing SDPA's inputs.
    constexpr uint NSG = TG / 32;
    const int S = prm[0], first = prm[1], nold = prm[2], cap = prm[3];
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int seg; uint unit; uint row0;
    if (tg < HQ)              { seg = 0; unit = tg;              row0 = unit * D; }
    else if (tg < HQ + HKV)   { seg = 1; unit = tg - HQ;         row0 = C0 + unit * D; }
    else if (tg < HQ + 2*HKV) { seg = 2; unit = tg - HQ - HKV;   row0 = C1 + unit * D; }
    else                      { seg = 3; unit = tg - HQ - 2*HKV; row0 = C2 + unit * DR; }
    const float qk_clip = consts[0], r_clip = consts[1], cscale = consts[2];

    threadgroup float ys[L][D];
    uint n = (seg == 3) ? DR : D;
    for (uint l = 0; l < L; ++l)
        for (uint i = tid; i < n; i += TG) ys[l][i] = float(y[(size_t)l * NROWS + row0 + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (seg == 1 || seg == 2) {
        for (uint d_i = tid; d_i < D; d_i += TG) {
            uint ch = unit * D + d_i;
            const device bfloat* cw = ((seg == 1) ? kconv : vconv) + ch * KC;
            const device float* st = (seg == 1) ? kst : vst;
            device float* xp = (seg == 1) ? kxp : vxp;
            float win[KC - 1 + L];
            for (int j = 0; j < KC - 1; ++j) { win[j] = st[j * DKV + ch]; xp[j * DKV + ch] = win[j]; }
            for (uint l = 0; l < L; ++l) { win[KC - 1 + l] = ys[l][d_i]; xp[(KC - 1 + l) * DKV + ch] = win[KC - 1 + l]; }
            for (uint l = 0; l < L; ++l) {
                float a = float(cw[0]) * win[l];
                for (int j = 1; j < KC; ++j) {
                    const float tap = float(cw[j]);
                    const float term = tap * win[l + j];
                    a = a + term;
                }
                const float conv = float(bfloat(a));
                const float res = conv + win[KC - 1 + l];
                const float o = res * cscale;
                ys[l][d_i] = float(bfloat(o));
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
        device bfloat* kvw = (device bfloat*)((seg == 1) ? kbuf : vbuf);
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            if (i >= n) continue;
            bfloat o = bfloat(vals[k] * f);
            if (seg == 0) qo[((size_t)unit * L + l) * D + i] = o;
            else if (seg == 3) rq[l][i] = o;
            else kvw[((size_t)unit * cap + nold + l) * D + i] = o;
        }
    }
    if (seg != 3) return;
    if (tid < L) so[unit * L + tid] = y[(size_t)tid * NROWS + C4 + unit];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // mask row (head unit, row l): column j is key first + j, at backward distance S - L + l - j
    for (uint l = 0; l < L; ++l) {
        device bfloat* mrow = mask + ((size_t)unit * L + l) * S;
        for (int j = int(tid); j < S; j += int(TG)) {
            const int dist = S - int(L) + int(l) - j;
            float b;
            if (dist < 0 || dist >= W) b = -INFINITY;
            else if (dist < R) {
                float a = 0.0f;
                for (uint i = 0; i < DR; ++i) a += float(rq[l][i]) * float(relp[i * R + dist]);
                b = float(bfloat(a));
            } else b = 0.0f;
            mrow[j] = bfloat(b);
        }
    }
"""

_SRC_SP = """
    // Kernel B' (parallel seg 3): SPLITS threadgroups per r-head, distance-major row-shared rel_proj.
    constexpr uint NSG = TG / 32;
    const int S = prm[0], first = prm[1], nold = prm[2], cap = prm[3];
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int seg; uint unit; uint row0; uint sp = 0;
    if (tg < HQ)              { seg = 0; unit = tg;              row0 = unit * D; }
    else if (tg < HQ + HKV)   { seg = 1; unit = tg - HQ;         row0 = C0 + unit * D; }
    else if (tg < HQ + 2*HKV) { seg = 2; unit = tg - HQ - HKV;   row0 = C1 + unit * D; }
    else {
        seg = 3;
        uint ridx = tg - HQ - 2 * HKV;
        unit = ridx / SPLITS;
        sp = ridx % SPLITS;
        row0 = C2 + unit * DR;
    }
    const float qk_clip = consts[0], r_clip = consts[1], cscale = consts[2];

    threadgroup float ys[L][D];
    uint n = (seg == 3) ? DR : D;
    for (uint l = 0; l < L; ++l)
        for (uint i = tid; i < n; i += TG) ys[l][i] = float(y[(size_t)l * NROWS + row0 + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (seg == 1 || seg == 2) {
        for (uint d_i = tid; d_i < D; d_i += TG) {
            uint ch = unit * D + d_i;
            const device bfloat* cw = ((seg == 1) ? kconv : vconv) + ch * KC;
            const device float* st = (seg == 1) ? kst : vst;
            device float* xp = (seg == 1) ? kxp : vxp;
            float win[KC - 1 + L];
            for (int j = 0; j < KC - 1; ++j) { win[j] = st[j * DKV + ch]; xp[j * DKV + ch] = win[j]; }
            for (uint l = 0; l < L; ++l) { win[KC - 1 + l] = ys[l][d_i]; xp[(KC - 1 + l) * DKV + ch] = win[KC - 1 + l]; }
            for (uint l = 0; l < L; ++l) {
                float a = float(cw[0]) * win[l];
                for (int j = 1; j < KC; ++j) {
                    const float tap = float(cw[j]);
                    const float term = tap * win[l + j];
                    a = a + term;
                }
                const float conv = float(bfloat(a));
                const float res = conv + win[KC - 1 + l];
                const float o = res * cscale;
                ys[l][d_i] = float(bfloat(o));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup bfloat rq[L][DR];
    for (uint l = sg; l < L; l += NSG) {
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
        device bfloat* kvw = (device bfloat*)((seg == 1) ? kbuf : vbuf);
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            if (i >= n) continue;
            bfloat o = bfloat(vals[k] * f);
            if (seg == 0) qo[((size_t)unit * L + l) * D + i] = o;
            else if (seg == 3) rq[l][i] = o;
            else kvw[((size_t)unit * cap + nold + l) * D + i] = o;
        }
    }
    if (seg != 3) return;
    if (sp == 0 && tid < L) so[unit * L + tid] = y[(size_t)tid * NROWS + C4 + unit];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 1. In-range distances dist in [0, min(R, S)): share relp loads across all L rows
    const int max_d = min(int(R), S);
    for (int dist = int(sp * TG + tid); dist < max_d; dist += int(SPLITS * TG)) {
        float a[L];
        for (uint l = 0; l < L; ++l) a[l] = 0.0f;
        for (uint i = 0; i < DR; ++i) {
            const float rv = float(relp[i * R + dist]);
            for (uint l = 0; l < L; ++l) a[l] += float(rq[l][i]) * rv;
        }
        for (uint l = 0; l < L; ++l) {
            const int j = S - int(L) + int(l) - dist;
            if (j >= 0) mask[((size_t)unit * L + l) * S + j] = bfloat(a[l]);
        }
    }
    // 2. Causal upper triangle (dist < 0: j > S - L + l)
    if (sp == 0 && tid < L) {
        const uint l = tid;
        device bfloat* mrow = mask + ((size_t)unit * L + l) * S;
        for (int j = S - int(L) + int(l) + 1; j < S; ++j) mrow[j] = bfloat(-INFINITY);
    }
    // 3. Far keys (dist >= R, only when S > R; j < S - R)
    const int far_end = S - int(R);
    for (int j = int(sp * TG + tid); j < far_end; j += int(SPLITS * TG)) {
        for (uint l = 0; l < L; ++l) {
            const int dist = S - int(L) + int(l) - j;
            if (dist >= int(R))
                mask[((size_t)unit * L + l) * S + j] = (dist >= int(W)) ? bfloat(-INFINITY) : bfloat(0.0f);
        }
    }
"""

_epi = mx.fast.metal_kernel(
    name="inkling_sliding_epilogue_sdpa",
    input_names=["y", "kconv", "vconv", "kst", "vst", "qscale", "rscale", "relp", "consts",
                 "kbuf", "vbuf", "prm"],
    output_names=["qo", "so", "mask", "kxp", "vxp"],
    source=_SRC,
)
_epi_sp = mx.fast.metal_kernel(
    name="inkling_sliding_epilogue_sdpa_sp",
    input_names=["y", "kconv", "vconv", "kst", "vst", "qscale", "rscale", "relp", "consts",
                 "kbuf", "vbuf", "prm"],
    output_names=["qo", "so", "mask", "kxp", "vxp"],
    source=_SRC_SP,
)


def _window(self, cache, length, dtype):
    """The window state and buffer for the fast path, or None."""
    from omlx.patches.inkling2 import cache as windows
    from omlx.patches.inkling2 import model as M
    from omlx.patches.qwen35_verify_qmm import is_row_exact_armed

    if not (ENABLED and self.attn.sliding and cache is not None and cache[0] is None and cache[1] is not None
            and 2 <= length <= min(preproj.MAX_ROWS, M._COMPILED_MAX_TOKENS) and is_row_exact_armed()
            and preproj.ready(self, length, dtype)):
        return None
    state = cache[1]
    buffer = windows._buffer(state)
    if (state.window <= 0 or state.window != self.attn.window or buffer.keys is None
            or buffer.n + length > buffer.capacity or any(buffer.pads) or buffer.keys.dtype != dtype
            or buffer.keys.shape[0] != 1 or self.attn.rel_extent > self.attn.window):
        STATS["fallback"] += 1
        return None
    return state, buffer


def _call(self, h, blocks, cache=None, bank=None, tau=None):
    if HOST_DIET and ENABLED and cache is not None and cache[0] is None and cache[1] is not None:
        af = self.__dict__.get("_af_fast")
        if af is not None:
            b, length, hidden = h.shape
            if 2 <= length <= _MAX_LEN and h.dtype == mx.bfloat16 and _ROW_EXACT():
                state = cache[1]
                buffer = _WIN._buffer(state)
                (dkv, hq, hkv, d, dr, c0, c1, c2, c3, c4, nrows, rel_ext, win_sz, conv_k, scale,
                 k_conv, v_conv, q_scale, r_scale, rel_proj, pp_consts, conv_k_m1, is_boundary,
                 loop_msg, grid_x, tpl_cache) = af
                kb = buffer.keys
                if (state.window == win_sz and kb is not None and buffer.n + length <= buffer.capacity
                        and not any(buffer.pads) and kb.dtype == mx.bfloat16 and kb.shape[0] == 1):
                    STATS["fast"] += 1
                    c_list = state.cache
                    base = _WIN.CONV
                    s0 = c_list[base]
                    s1 = c_list[base + 1]
                    s2 = c_list[base + 2]
                    s3 = c_list[base + 3]
                    if s0 is None: s0 = mx.zeros((b, conv_k_m1, dkv), dtype=mx.float32)
                    if s1 is None: s1 = mx.zeros((b, conv_k_m1, dkv), dtype=mx.float32)
                    if s2 is None: s2 = mx.zeros((b, conv_k_m1, hidden), dtype=mx.float32)
                    if s3 is None: s3 = mx.zeros((b, conv_k_m1, hidden), dtype=mx.float32)
                    messages = loop_msg(*bank) if bank is not None else None
                    if _MIXA_ON and _MIXA_MOD.ok(self, h, blocks, messages):
                        y, h_n = _MIXA_MOD.project(self, h, blocks)
                    else:
                        xq, xk, xv, h_n = preproj.attn_inputs(self, h, blocks, messages)
                        y = preproj.project_a(self, xq, xk, xv)
                    nold = buffer.n
                    first = _WIN._floor_tile(nold - (win_sz - 1))
                    cap = buffer.capacity
                    S = nold + length - first
                    vb = buffer.values
                    prm = mx.array([S, first, nold, cap], dtype=mx.int32)
                    hql = hq * length
                    if _EPI2_SP > 0:
                        tg_sp = _EPI2_TG
                        tkey = (length, _EPI2_SP, tg_sp)
                        tpl = tpl_cache.get(tkey)
                        if tpl is None:
                            tpl = [("L", length), ("NROWS", nrows), ("TG", tg_sp), ("C0", c0), ("C1", c1), ("C2", c2),
                                   ("C4", c4), ("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr), ("R", rel_ext),
                                   ("W", win_sz), ("DKV", dkv), ("KC", conv_k), ("SPLITS", _EPI2_SP)]
                            tpl_cache[tkey] = tpl
                        qo, so, mask, kxp, vxp = _epi_sp(
                            inputs=[y, k_conv, v_conv, s0, s1, q_scale, r_scale, rel_proj,
                                    pp_consts, kb, vb, prm],
                            template=tpl,
                            grid=((hq + 2 * hkv + hq * _EPI2_SP) * tg_sp, 1, 1),
                            threadgroup=(tg_sp, 1, 1),
                            output_shapes=[(1, hql, 1, d), (hql,), (1, hql, 1, S),
                                           (b, conv_k_m1 + length, dkv), (b, conv_k_m1 + length, dkv)],
                            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.float32, mx.float32],
                        )
                    else:
                        tpl = tpl_cache.get(length)
                        if tpl is None:
                            tpl = [("L", length), ("NROWS", nrows), ("TG", _BTG), ("C0", c0), ("C1", c1), ("C2", c2),
                                   ("C4", c4), ("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr), ("R", rel_ext),
                                   ("W", win_sz), ("DKV", dkv), ("KC", conv_k)]
                            tpl_cache[length] = tpl
                        qo, so, mask, kxp, vxp = _epi(
                            inputs=[y, k_conv, v_conv, s0, s1, q_scale, r_scale, rel_proj,
                                    pp_consts, kb, vb, prm],
                            template=tpl,
                            grid=(grid_x, 1, 1),
                            threadgroup=(_BTG, 1, 1),
                            output_shapes=[(1, hql, 1, d), (hql,), (1, hql, 1, S),
                                           (b, conv_k_m1 + length, dkv), (b, conv_k_m1 + length, dkv)],
                            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.float32, mx.float32],
                        )
                    c_list[0] = c_list[1] = buffer.view = None
                    nnew = nold + length
                    buffer.n = nnew
                    _WIN._publish(state, buffer)
                    kd, vd = mx.depends([c_list[0], c_list[1]], [qo])
                    c_list[0], c_list[1] = kd, vd
                    buffer.view = kd
                    kview = kb[:, :, first:nnew]
                    vview = vb[:, :, first:nnew]
                    if _ATTN == "omlx":
                        out = _SDPA_DECODE(qo, kview, vview, scale, mask=mask, sinks=so)
                    elif _ATTN == "gqa":
                        out = _GQA_ATTN(qo, kview, vview, mask, so, scale)
                    else:
                        out = mx.fast.scaled_dot_product_attention(qo, kview, vview, scale=scale, mask=mask, sinks=so)
                    out = out.reshape(1, hq, length, d)
                    if is_boundary:
                        blocks.append(h_n)
                    gate = y[..., c3:c4]
                    h, s2, s3 = self.__dict__["_post_exact"](out, gate, h, blocks, s2, s3, messages)
                    state._omlx_verify_xp = {0: kxp, 1: vxp, 2: s2, 3: s3}
                    c_list[base] = kxp[:, -conv_k_m1:]
                    c_list[base + 1] = vxp[:, -conv_k_m1:]
                    c_list[base + 2] = s2[:, -conv_k_m1:]
                    c_list[base + 3] = s3[:, -conv_k_m1:]
                    return h
                STATS["fallback"] += 1
                return _ORIG_CALL(self, h, blocks, cache, bank, tau)
    from omlx.patches.inkling2 import cache as windows
    from omlx.patches.inkling2 import model as M

    b, length, hidden = h.shape
    win = _window(self, cache, length, h.dtype)
    if win is None:
        return _ORIG_CALL(self, h, blocks, cache, bank, tau)
    STATS["fast"] += 1
    state, buffer = win
    conv = state
    a = self.attn
    base = windows.CONV
    dkv = a.dkv
    states = []
    for slot, width in ((0, dkv), (1, dkv), (2, hidden), (3, hidden)):
        s = conv[base + slot]
        if s is None:
            s = mx.zeros((b, self._conv_k - 1, width), dtype=mx.float32)
        states.append(s)
    for norm in (self.attn_norm, self.mlp_norm):
        M._keep_fp32_weight(norm)
    messages = self.loop_message(*bank) if bank is not None else None

    import mixa
    if mixa.ok(self, h, blocks, messages):
        y, h_n = mixa.project(self, h, blocks)
    else:
        xq, xk, xv, h_n = preproj.attn_inputs(self, h, blocks, messages)
        y = preproj.project_a(self, xq, xk, xv)

    hq, hkv, d, dr = a.n_heads, a.n_kv, a.head_dim, a.d_rel
    c0, c1, c2, c3, c4 = a._cuts
    nrows = a.in_proj.weight.shape[0]
    first = windows._floor_tile(buffer.n - (state.window - 1))
    nold = buffer.n
    cap = buffer.capacity
    S = nold + length - first
    kb, vb = buffer.keys, buffer.values
    prm = mx.array([S, first, nold, cap], dtype=mx.int32)
    if _EPI2_SP > 0:
        tg_sp = _EPI2_TG
        qo, so, mask, kxp, vxp = _epi_sp(
            inputs=[y, a.k_conv, a.v_conv, states[0], states[1], a.q_scale, a.r_scale, a.rel_proj,
                    self._preproj_consts, kb, vb, prm],
            template=[("L", length), ("NROWS", nrows), ("TG", tg_sp), ("C0", c0), ("C1", c1), ("C2", c2),
                      ("C4", c4), ("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr), ("R", a.rel_extent),
                      ("W", a.window), ("DKV", dkv), ("KC", a.conv_k), ("SPLITS", _EPI2_SP)],
            grid=((hq + 2 * hkv + hq * _EPI2_SP) * tg_sp, 1, 1),
            threadgroup=(tg_sp, 1, 1),
            output_shapes=[(1, hq * length, 1, d), (hq * length,), (1, hq * length, 1, S),
                           (b, a.conv_k - 1 + length, dkv), (b, a.conv_k - 1 + length, dkv)],
            output_dtypes=[h.dtype, h.dtype, h.dtype, mx.float32, mx.float32],
        )
    else:
        qo, so, mask, kxp, vxp = _epi(
            inputs=[y, a.k_conv, a.v_conv, states[0], states[1], a.q_scale, a.r_scale, a.rel_proj,
                    self._preproj_consts, kb, vb, prm],
            template=[("L", length), ("NROWS", nrows), ("TG", _BTG), ("C0", c0), ("C1", c1), ("C2", c2),
                      ("C4", c4), ("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr), ("R", a.rel_extent),
                      ("W", a.window), ("DKV", dkv), ("KC", a.conv_k)],
            grid=((2 * hq + 2 * hkv) * _BTG, 1, 1),
            threadgroup=(_BTG, 1, 1),
            output_shapes=[(1, hq * length, 1, d), (hq * length,), (1, hq * length, 1, S),
                           (b, a.conv_k - 1 + length, dkv), (b, a.conv_k - 1 + length, dkv)],
            output_dtypes=[h.dtype, h.dtype, h.dtype, mx.float32, mx.float32],
        )
    # the window append happened inside the kernel: publish the new extent, and make
    # everything that reads the state (or the buffers) wait for it
    state.cache[windows.KEYS] = state.cache[windows.VALUES] = buffer.view = None
    buffer.n += length
    windows._publish(state, buffer)
    kd, vd = mx.depends([state.cache[windows.KEYS], state.cache[windows.VALUES]], [qo])
    state.cache[windows.KEYS], state.cache[windows.VALUES] = kd, vd
    buffer.view = kd
    kview = kb[:, :, first:nold + length]
    vview = vb[:, :, first:nold + length]
    if _ATTN == "gqa":
        out = __import__("gqattn").attention(qo, kview, vview, mask, so, a.scale)
    elif _ATTN == "omlx":
        from omlx.custom_kernels.attention.fast import sdpa_decode
        out = sdpa_decode(qo, kview, vview, a.scale, mask=mask, sinks=so)
    else:
        out = mx.fast.scaled_dot_product_attention(qo, kview, vview, scale=a.scale, mask=mask, sinks=so)
    out = out.reshape(1, hq, length, d)

    if self.is_boundary:
        blocks.append(h_n)
    gate = y[..., c3:c4]
    h, s2, s3 = self._post_exact(out, gate, h, blocks, states[2], states[3], messages)
    padded = (kxp, vxp, s2, s3)
    conv._omlx_verify_xp = dict(enumerate(padded))
    keep = self._conv_k - 1
    for slot, window in enumerate(padded):
        conv[base + slot] = window[:, -keep:]
    return h


_ORIG_CALL = None


def install_text_model(text_model) -> int:
    """Install before overlap (which wraps the layer call). Needs preproj (and vattn's
    rows-as-heads SDPA is what it reproduces)."""
    global _ORIG_CALL
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None) or os.environ.get("INKLING_ATTNFUSE") == "0":
        return 0
    if _ORIG_CALL is None:
        _ORIG_CALL = M.Inkling2Layer.__call__
        M.Inkling2Layer.__call__ = _call
    if HOST_DIET:
        _init_diet()
        for layer in text_model.layers:
            if preproj.ready(layer, 3, mx.bfloat16):
                a = layer.attn
                if a.rel_extent <= a.window:
                    M._keep_fp32_weight(layer.attn_norm)
                    M._keep_fp32_weight(layer.mlp_norm)
                    c0, c1, c2, c3, c4 = a._cuts
                    loop_msg = layer.loop_message if "loop_message" in layer else None
                    af = (a.dkv, a.n_heads, a.n_kv, a.head_dim, a.d_rel, c0, c1, c2, c3, c4,
                          a.in_proj.weight.shape[0], a.rel_extent, a.window, a.conv_k, a.scale,
                          a.k_conv, a.v_conv, a.q_scale, a.r_scale, a.rel_proj,
                          layer._preproj_consts, layer._conv_k - 1, layer.is_boundary,
                          loop_msg, (2 * a.n_heads + 2 * a.n_kv) * _BTG, {})
                    object.__setattr__(layer, "_af_fast", af)
    return sum(1 for layer in text_model.layers if preproj.ready(layer, 3, mx.bfloat16))


def install(model) -> int:
    return install_text_model(model.model)
