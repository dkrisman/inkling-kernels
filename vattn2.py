"""Sliding-window verify attention with the window append folded in (``Inkling2Attention.attend``).

For a sliding visit of a row-exact MTP verify (batch 1, 2..MAX_ROWS rows) the live path runs

  windows.append (two SliceUpdates into the window buffers)  ||  vattn layout kernel (mask, q, sinks)
  -> MLX SDPA over the window

Here one kernel does it: threadgroups of (kv head, key chunk); each simdgroup streams its keys
from device memory and keeps an online softmax for all G*L queries of its kv head (every K/V
load is shared by them, as in MLX's sdpa_vector but grouped); the threadgroup merges its
simdgroups, and the last threadgroup of each kv head (atomic counter) merges the chunks and
the per-(row, head) sink. The relative bias, causal limit and window are computed inline.
The chunk's own new keys and values are read from the projection outputs, so the kernel does
not wait for the append; threadgroup chunk 0 writes them into the window buffers in place
(the buffers are inputs: the write is invisible to MLX, so the published state views are made
to depend on the kernel's output). FP32 throughout, like SDPA.

Falls back to the live path for anything else (re-cut of the window buffer, left padding,
other shapes).
"""

from __future__ import annotations

import os

import mlx.core as mx

MAX_ROWS = 4
CK = int(os.environ.get("INKLING_VATTN2_CK", "128"))     # keys per threadgroup
NT = int(os.environ.get("INKLING_VATTN2_NT", "128"))     # threads per threadgroup
_K = {}

_SRC = """
    constexpr uint NQ = G * L;
    constexpr uint NSG = NT / 32;
    constexpr uint KPS = CK / NSG;               // keys per simdgroup
    const int S = prm[0], first = prm[1], nold = prm[2], nch = prm[3], cap = prm[4];
    const float scale = sc[0];
    const uint tg = threadgroup_position_in_grid.x;
    const uint kvh = tg / uint(nch), ch = tg % uint(nch);
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int old = S - int(L);                  // keys [0, old) come from the buffer

    // chunk 0 appends this block's keys and values to the window buffers (in place)
    if (ch == 0) {
        device bfloat* kw = (device bfloat*)kbuf;
        device bfloat* vw = (device bfloat*)vbuf;
        for (uint i = tid; i < L * D; i += NT) {
            const uint r = i / D, d = i % D;
            const size_t dst = ((size_t)kvh * cap + nold + r) * D + d;
            kw[dst] = knew[r * knew_strides[1] + kvh * knew_strides[2] + d * knew_strides[3]];
            vw[dst] = vnew[r * vnew_strides[1] + kvh * vnew_strides[2] + d * vnew_strides[3]];
        }
    }

    float qv[NQ][4];
    for (uint qi = 0; qi < NQ; ++qi) {
        const uint r = qi % L, h = kvh * G + qi / L;
        for (uint e = 0; e < 4; ++e)
            qv[qi][e] = float(q[r * q_strides[1] + h * q_strides[2] + (lane * 4 + e) * q_strides[3]]);
    }
    float m[NQ], ls[NQ], o[NQ][4];
    for (uint qi = 0; qi < NQ; ++qi) {
        m[qi] = -INFINITY; ls[qi] = 0.0f;
        for (uint e = 0; e < 4; ++e) o[qi][e] = 0.0f;
    }
    const int j0 = int(ch * CK + sg * KPS);
    const int j1 = min(j0 + int(KPS), S);
    for (int j = j0; j < j1; ++j) {
        float4 kk, vv;
        if (j < old) {
            const size_t off = ((size_t)kvh * cap + first + j) * D + lane * 4;
            kk = float4(*(const device bfloat4*)(kbuf + off));
            vv = float4(*(const device bfloat4*)(vbuf + off));
        } else {
            const int r = j - old;
            for (uint e = 0; e < 4; ++e) {
                kk[e] = float(knew[r * knew_strides[1] + kvh * knew_strides[2] + (lane * 4 + e) * knew_strides[3]]);
                vv[e] = float(vnew[r * vnew_strides[1] + kvh * vnew_strides[2] + (lane * 4 + e) * vnew_strides[3]]);
            }
        }
        for (uint qi = 0; qi < NQ; ++qi) {
            const float dsum = simd_sum(dot(float4(qv[qi][0], qv[qi][1], qv[qi][2], qv[qi][3]), kk));
            const int r = int(qi % L);
            const int dist = old + r - j;
            if (dist < 0 || (W > 0 && dist >= W)) continue;
            const uint h = kvh * G + qi / L;
            float s = dsum * scale;
            if (dist < R) s += float(rel[r * rel_strides[1] + h * rel_strides[2] + dist * rel_strides[3]]);
            const float mn = max(m[qi], s);
            const float f = metal::exp(m[qi] - mn);
            const float p = metal::exp(s - mn);
            ls[qi] = ls[qi] * f + p;
            for (uint e = 0; e < 4; ++e) o[qi][e] = o[qi][e] * f + p * vv[e];
            m[qi] = mn;
        }
    }

    // merge the simdgroups of this threadgroup
    threadgroup float tm[NSG][NQ], tl[NSG][NQ];
    threadgroup float to[NSG][NQ][D];
    for (uint qi = 0; qi < NQ; ++qi) {
        if (lane == 0) { tm[sg][qi] = m[qi]; tl[sg][qi] = ls[qi]; }
        for (uint e = 0; e < 4; ++e) to[sg][qi][lane * 4 + e] = o[qi][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t pbase = ((size_t)kvh * nch + ch) * NQ;
    for (uint i = tid; i < NQ * D; i += NT) {
        const uint qi = i / D, d = i % D;
        float M = -INFINITY;
        for (uint s2 = 0; s2 < NSG; ++s2) M = max(M, tm[s2][qi]);
        float lsum = 0.0f, osum = 0.0f;
        if (M > -INFINITY) {
            for (uint s2 = 0; s2 < NSG; ++s2) {
                const float e = metal::exp(tm[s2][qi] - M);
                lsum += e * tl[s2][qi];
                osum += e * to[s2][qi][d];
            }
        }
        if (d == 0) { pm[pbase + qi] = M; pl[pbase + qi] = lsum; }
        po[(pbase + qi) * D + d] = osum;
    }
"""

# merge the chunks and the zero-value sink: one thread per (row, head, dim)
_COMBINE = """
    constexpr uint NQ = G * L;
    const int nch = prm[3];
    const uint i = thread_position_in_grid.x;
    if (i >= L * HQ * D) return;
    const uint d = i % D, rh = i / D, h = rh % HQ, r = rh / HQ;
    const uint kvh = h / G, qi = (h % G) * L + r;
    const float sk = float(sink[r * sink_strides[1] + h * sink_strides[2]]);
    const size_t b0 = (size_t)kvh * nch * NQ + qi;
    float M = sk;
    for (int c = 0; c < nch; ++c) M = max(M, pm[b0 + c * NQ]);
    float den = metal::exp(sk - M), num = 0.0f;
    for (int c = 0; c < nch; ++c) {
        const float mc = pm[b0 + c * NQ];
        if (mc == -INFINITY) continue;
        const float e = metal::exp(mc - M);
        den += e * pl[b0 + c * NQ];
        num += e * po[(b0 + c * NQ) * D + d];
    }
    out[i] = OUT_T(num / den);
"""


def _kernel():
    if "k" not in _K:
        _K["k"] = mx.fast.metal_kernel(
            name="ik_vattn2", input_names=["q", "knew", "vnew", "kbuf", "vbuf", "rel", "sink", "prm", "sc"],
            output_names=["pm", "pl", "po"], source=_SRC, ensure_row_contiguous=False)
        _K["c"] = mx.fast.metal_kernel(
            name="ik_vattn2_combine", input_names=["pm", "pl", "po", "sink", "prm"],
            output_names=["out"], source=_COMBINE, ensure_row_contiguous=False)
    return _K["k"], _K["c"]


def window_attention(q, knew, vnew, kbuf, vbuf, rel, sink, *, first, nold, scale, window):
    """q [1, L, HQ, D], knew/vnew [1, L, HKV, D] (any strides); kbuf/vbuf [1, HKV, CAP, D] row
    contiguous window buffers holding keys [first, nold); rel [1, L, HQ, R]; sink [1, L, HQ].
    Attends each row r to keys up to its own position (nold + r) within the window, writes
    knew/vnew into the buffers at [nold, nold + L). Returns [1, L, HQ, D]."""
    _, L, hq, d = q.shape
    hkv, cap = int(kbuf.shape[1]), int(kbuf.shape[2])
    S = nold + L - first
    nch = -(-S // CK)
    R = int(rel.shape[-1])
    g = hq // hkv
    nq = g * L
    prm = mx.array([S, first, nold, nch, cap, 0, 0, 0], dtype=mx.int32)
    kchunk, kcomb = _kernel()
    pm, pl, po = kchunk(
        inputs=[q, knew, vnew, kbuf, vbuf, rel, sink, prm, mx.array([scale], dtype=mx.float32)],
        template=[("L", L), ("G", g), ("HQ", hq), ("D", d), ("R", R), ("W", int(window or 0)),
                  ("CK", CK), ("NT", NT)],
        grid=(hkv * nch * NT, 1, 1), threadgroup=(NT, 1, 1),
        output_shapes=[(hkv * nch * nq,), (hkv * nch * nq,), (hkv * nch * nq * d,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    out, = kcomb(
        inputs=[pm, pl, po, sink, prm],
        template=[("L", L), ("G", g), ("HQ", hq), ("D", d), ("OUT_T", q.dtype)],
        grid=(L * hq * d, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, L, hq, d)], output_dtypes=[q.dtype])
    return out


def eligible(q, rel) -> bool:
    return (q.shape[0] == 1 and 2 <= q.shape[2] <= MAX_ROWS and q.shape[3] == 128
            and q.dtype == mx.bfloat16 and (q.shape[1] // 8) * q.shape[2] <= 16)


_ORIG = {}
ENABLED = True
STATS = {"fast": 0, "fallback": 0}


def _attend(self, q, k, v, rel, sink, kv, state=None):
    from omlx.patches.inkling2 import cache as windows
    from omlx.patches.qwen35_verify_qmm import is_row_exact_armed

    if not (ENABLED and kv is None and state is not None and self.sliding and is_row_exact_armed()
            and eligible(q, rel) and k.shape[1] * (q.shape[1] // k.shape[1]) == q.shape[1]):
        return _ORIG["attend"](self, q, k, v, rel, sink, kv, state)
    buffer = windows._buffer(state)
    L = q.shape[2]
    window = state.window
    if (window <= 0 or buffer.keys is None or buffer.n + L > buffer.capacity or any(buffer.pads)
            or buffer.keys.dtype != q.dtype or buffer.keys.shape[0] != 1):
        STATS["fallback"] += 1
        return _ORIG["attend"](self, q, k, v, rel, sink, kv, state)
    STATS["fast"] += 1
    first = windows._floor_tile(buffer.n - (window - 1))
    nold = buffer.n
    kb, vb = buffer.keys, buffer.values
    state.cache[windows.KEYS] = state.cache[windows.VALUES] = buffer.view = None
    out = window_attention(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3),
                           kb, vb, rel, sink, first=first, nold=nold, scale=self.scale, window=self.window)
    buffer.n += L
    windows._publish(state, buffer)
    # the buffers were written by the kernel: anything reading the state waits for it
    kd, vd = mx.depends([state.cache[windows.KEYS], state.cache[windows.VALUES]], [out])
    state.cache[windows.KEYS], state.cache[windows.VALUES] = kd, vd
    buffer.view = kd
    return out.transpose(0, 2, 1, 3)


def install_text_model(text_model) -> int:
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None) or os.environ.get("INKLING_VATTN2") == "0":
        return 0
    if "attend" not in _ORIG:
        _ORIG["attend"] = M.Inkling2Attention.attend
        M.Inkling2Attention.attend = _attend
    return sum(1 for layer in text_model.layers if layer.attn.sliding)


def install(model) -> int:
    return install_text_model(model.model)
