"""Exact stochastic MTP acceptance in four kernels (opt-in: INKLING_DRAFT=...,accept).

oMLX settles each stochastic verify cycle on the GPU before the drafter can start, so the
acceptance step sits on the cycle's critical path. Its nucleus path (top-p on each row's 512
likeliest tokens) is ~30 small dependent ops, ~0.3 ms per cycle at k=2. Here:

  K1 hist     many threadgroups per row: probability mass per log-prob bucket (12-bit key of
              -lp, threadgroup-local atomics, flushed to a global histogram) and row totals.
  K2 gather   every threadgroup finds the bucket holding the top-p cutoff (same deterministic
              scan) and gathers that bucket's values (at most CAP per row).
  K3 sample   every threadgroup resolves the exact cutoff among the gathered values, then over
              its slice of the row: kept mass sum exp(lp/T), and a Gumbel-max draw (lp/T plus
              Gumbel noise from a counter hash) over kept tokens outside the draft's q support.
  K4 finish   per row: the kept mass, the draft's q support (residual max(p - q, 0)), the
              acceptance test, the packet [m, drafts, residual draws, bonus, exact].

Same rule as oMLX's top-p (apply_top_p / _nucleus_support): a token is dropped once the mass
of strictly likelier tokens reaches top_p * total, and ties at the cutoff are kept. Same
acceptance as _stochastic_verify_tokens: accept draft j iff log u < log p - log q, residual
max(p - q, 0) (p when that is empty), bonus from p of the last row. Gumbel-max draws are exact
samples, and any order of tokens gives the same distribution. A row whose cutoff bucket holds
more than CAP values reports exact=0, and oMLX's _settled_verify redraws that cycle densely.
"""

from __future__ import annotations

import logging

import mlx.core as mx

log = logging.getLogger("inkling_kernels")

BITS = 12          # log-prob buckets: top 12 bits of the f32 bit pattern of -lp
NB = 48            # threadgroups per row for the vocabulary passes
TG = 256
CAP = 2048         # values gathered from the cutoff bucket (whole row)
CAPT = 512         # ... per threadgroup slice (similar tokens cluster by id)
import os as _os
BLOCK = _os.environ.get("INKLING_ACCEPT_BLOCK", "0") == "1"   # block verification (K4)

_HEADER = """
static inline uint triple32(uint x) {
    x ^= x >> 17; x *= 0xed5ad4bbu; x ^= x >> 11; x *= 0xac4c1b51u;
    x ^= x >> 15; x *= 0x31848babu; x ^= x >> 14; return x;
}
static inline float uniform01(uint s0, uint s1, uint row, uint x) {
    uint h = triple32(x + triple32(row * 0x9e3779b9u ^ s0));
    h = triple32(h ^ s1);
    return (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}
static inline uint lp_key(float v, uint shift) {
    float nv = v >= 0.0f ? 0.0f : -v;
    return as_type<uint>(nv) >> shift;
}
"""

# K1 ---------------------------------------------------------------------------------------
_HIST = """
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint row = tg / NB, part = tg % NB;
    uint span = (V + NB - 1) / NB;
    uint lo = part * span, hi = min((uint)V, lo + span);
    threadgroup atomic<float> h[1 << BITS];
    for (uint b = tid; b < (1u << BITS); b += TGS)
        atomic_store_explicit(&h[b], 0.0f, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* x = lp + row * V;
    uint lane = thread_index_in_simdgroup;
    float floor_lp = params[2];
    float tail = 0.0f;
    for (uint base = lo; base < hi; base += TGS) {
        uint i = base + tid;
        float v = i < hi ? x[i] : -INFINITY;
        bool live = v > -INFINITY;
        float m = live ? exp(v) : 0.0f;
        // below the floor the cutoff cannot fall (those tokens hold < (1 - top_p) of the
        // mass): one tail bucket, accumulated without atomics
        bool deep = live && v < floor_lp;
        tail += deep ? m : 0.0f;
        int b = (live && !deep) ? int(lp_key(v, 31 - BITS)) : -1;
        // simdgroup-aggregated atomics: one add per distinct bucket among the 32 lanes
        while (true) {
            int lead = simd_max(b);
            if (lead < 0) break;
            float sm = simd_sum(b == lead ? m : 0.0f);
            if (b == lead) {
                if (lane == simd_min(b == lead ? lane : 64u))
                    atomic_fetch_add_explicit(&h[lead], sm, memory_order_relaxed);
                b = -1;
            }
        }
    }
    tail = simd_sum(tail);
    if (lane == 0 && tail != 0.0f)
        atomic_fetch_add_explicit(&h[(1u << BITS) - 1], tail, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < (1u << BITS); b += TGS) {
        float m = atomic_load_explicit(&h[b], memory_order_relaxed);
        if (m != 0.0f)
            atomic_fetch_add_explicit(&hist[row * (1u << BITS) + b], m, memory_order_relaxed);
    }
"""

# shared by K2/K3: the cutoff bucket from the global histogram (deterministic in every group)
_FIND = """
    // buckets in ascending key = descending probability; each thread owns PER consecutive ones
    const uint NBK = 1u << BITS, PER = NBK / TGS;
    threadgroup float scan[TGS];
    threadgroup int bsel[TGS];
    threadgroup float asel[TGS];
    threadgroup float rowtot[1];
    const device float* hr = hist + row * NBK;
    float s = 0.0f;
    for (uint j = 0; j < PER; ++j) s += hr[tid * PER + j];
    scan[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {   // exclusive prefix, serial and fixed order: identical in every group
        float acc = 0.0f;
        for (uint t = 0; t < TGS; ++t) { float v = scan[t]; scan[t] = acc; acc += v; }
        rowtot[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ptot = top_p * rowtot[0];
    float above = scan[tid];
    int bfound = -1; float best_above = 0.0f;
    for (uint j = 0; j < PER; ++j) {
        float m = hr[tid * PER + j];
        if (m > 0.0f && above < ptot) { bfound = int(tid * PER + j); best_above = above; }
        above += m;
    }
    bsel[tid] = bfound; asel[tid] = best_above;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int b = -1; float a = 0.0f;
        for (uint t = 0; t < TGS; ++t) if (bsel[t] > b) { b = bsel[t]; a = asel[t]; }
        bsel[0] = b; asel[0] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int bstar = bsel[0];
    float above_star = asel[0];
"""

# K2 ---------------------------------------------------------------------------------------
_GATHER = """
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint row = tg / NB, part = tg % NB;
    uint span = (V + NB - 1) / NB;
    uint lo = part * span, hi = min((uint)V, lo + span);
    float top_p = params[0];
""" + _FIND + """
    threadgroup atomic<uint> lc;
    if (tid == 0) atomic_store_explicit(&lc, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* x = lp + row * V;
    for (uint i = lo + tid; i < hi; i += TGS) {
        float v = x[i];
        if (v > -INFINITY && int(lp_key(v, 31 - BITS)) == bstar) {
            uint slot = atomic_fetch_add_explicit(&lc, 1u, memory_order_relaxed);
            if (slot < CAPT) cand[tg * CAPT + slot] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) cnt[tg] = atomic_load_explicit(&lc, memory_order_relaxed);
"""

# K3 ---------------------------------------------------------------------------------------
_SAMPLE = """
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint row = tg / NB, part = tg % NB;
    uint span = (V + NB - 1) / NB;
    uint lo = part * span, hi = min((uint)V, lo + span);
    float top_p = params[0], inv_t = params[1];
    uint s0 = seed[0], s1 = seed[1];
""" + _FIND + """
    // exact cutoff: the smallest gathered value whose strictly-likelier mass is below ptot
    threadgroup float cv[CAP];
    threadgroup float cm[CAP];
    threadgroup float cmin[TGS];
    threadgroup uint offs[NB + 1];
    if (tid == 0) {
        uint acc = 0; bool fits = true;
        for (uint t = 0; t < NB; ++t) { uint c = cnt[row * NB + t]; offs[t] = acc; acc += min(c, (uint)CAPT); fits &= c <= CAPT; }
        offs[NB] = fits ? acc : 0xffffffffu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = offs[NB];
    bool ok = n <= CAP && bstar >= 0;
    n = ok ? n : 0u;   // overflow: the packet is discarded (exact=0), skip the resolve
    if (ok) {
        for (uint t = 0; t < NB; ++t) {
            uint c = offs[t + 1 < NB ? t + 1 : NB] - offs[t];
            if (t + 1 == NB) c = n - offs[t];
            for (uint i = tid; i < c; i += TGS) {
                float v = cand[(row * NB + t) * CAPT + i];
                cv[offs[t] + i] = v; cm[offs[t] + i] = exp(v);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mine = INFINITY;
    for (uint i = tid; i < n; i += TGS) {
        float v = cv[i], sa = above_star;
        for (uint j = 0; j < n; ++j) sa += cv[j] > v ? cm[j] : 0.0f;
        if (sa < ptot) mine = min(mine, v);
    }
    cmin[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float c = INFINITY; for (uint t = 0; t < TGS; ++t) c = min(c, cmin[t]); cmin[0] = c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cut = ok ? cmin[0] : -INFINITY;
    // this slice: kept mass and the Gumbel-max draw outside the q support of draft rows
    threadgroup int sup[C];
    bool draft_row = row < K;
    for (uint i = tid; i < C; i += TGS) sup[i] = draft_row ? qids[row * C + i] : -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* x = lp + row * V;
    float z = 0.0f, best = -INFINITY; int bidx = -1;
    for (uint i = lo + tid; i < hi; i += TGS) {
        float v = x[i];
        if (v >= cut && v > -INFINITY) {
            z += exp(v * inv_t);
            bool in_sup = false;
            for (uint j = 0; j < C; ++j) in_sup |= sup[j] == int(i);
            if (!in_sup) {
                float g = v * inv_t - log(-log(uniform01(s0, s1, row, i)));
                if (g > best) { best = g; bidx = int(i); }
            }
        }
    }
    threadgroup float rz[TGS / 32];
    threadgroup float rb[TGS / 32];
    threadgroup int ri[TGS / 32];
    float zs = simd_sum(z);
    float bm = simd_max(best);
    int bi = simd_min(best == bm && bidx >= 0 ? bidx : 0x7fffffff);
    uint sg = simdgroup_index_in_threadgroup;
    if (thread_index_in_simdgroup == 0) { rz[sg] = zs; rb[sg] = bm; ri[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float zt = 0.0f, b = -INFINITY; int ix = 0x7fffffff;
        for (uint t = 0; t < TGS / 32; ++t) {
            zt += rz[t];
            if (rb[t] > b || (rb[t] == b && ri[t] < ix)) { b = rb[t]; ix = ri[t]; }
        }
        pz[tg] = zt; pb[tg] = b; pidx[tg] = ix;
        if (part == 0) { cuts[row] = cut; oks[row] = ok ? 1 : 0; }
    }
"""

# K4 ---------------------------------------------------------------------------------------
# BLOCK=1: block verification (Sun et al., arXiv 2403.10444, Algorithm 2). Running weights
# P_{-1} = 1, P_j = min(P_{j-1} p_j(x_j) / q_j(x_j), 1); row r's residual is
# max(P_{r-1} p_r - q_r, 0) with mass S_r; tau = the largest t with u_t <= h_t, where
# h_K = P_{K-1} and h_t = S_t / (S_t + 1 - P_{t-1}). Same output distribution, more accepted
# drafts in expectation; same packet. BLOCK=0 is the tokenwise rule of _stochastic_verify_tokens.
_FINISH = """
    uint tid = thread_position_in_threadgroup.x;
    uint row = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    float inv_t = params[1];
    uint s0 = seed[0], s1 = seed[1];
    threadgroup float lpat[8];
    threadgroup int res[8];
    threadgroup float lw[9];     // log P_{r-1} for row r (BLOCK)
    threadgroup float sres[8];   // residual mass S_r (BLOCK)
    float b = -INFINITY, lz = 0.0f, cut = 0.0f; int ix = 0x7fffffff;
    const device float* x = lp + row * V;
    if (row <= K) {
        // kept mass and the best outside-support draw from the slices
        float zt = 0.0f;
        for (uint t = lane; t < NB; t += 32) {
            uint g = row * NB + t;
            zt += pz[g];
            if (pb[g] > b || (pb[g] == b && pidx[g] < ix)) { b = pb[g]; ix = pidx[g]; }
        }
        zt = simd_sum(zt);
        float bb = simd_max(b);
        ix = simd_min(b == bb ? ix : 0x7fffffff);
        b = bb;
        cut = cuts[row];
        lz = log(zt);
        if (row < K) {
            int d = int(drafts[row]);
            float lq_d = -INFINITY;
            for (uint j = lane; j < C; j += 32)
                if (qids[row * C + j] == d) lq_d = max(lq_d, qlogq[row * C + j]);
            lq_d = simd_max(lq_d);
            float v = x[d];
            float lp_d = (v >= cut && v > -INFINITY) ? v * inv_t - lz : -INFINITY;
            if (lane == 0) lpat[row] = lp_d - lq_d;
        } else if (lane == 0) {
            res[row] = ix;   // bonus
        }
    }
    float lwr = 0.0f;   // log of this row's residual weight
    if (BLOCK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float a = 0.0f;
            lw[0] = 0.0f;
            for (uint j = 0; j < K; ++j) {
                float r = lpat[j];
                a = (a == -INFINITY || r == -INFINITY) ? -INFINITY : min(a + r, 0.0f);
                lw[j + 1] = a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row < K) lwr = lw[row];
    }
    if (row < K) {
        // residual max(W p - q, 0) on the q support (W = 1 unless BLOCK), one support token
        // per lane; outside the support it is W p
        float W = exp(lwr);
        float rb = -INFINITY, pbest = -INFINITY;
        int rix = 0x7fffffff, pix = 0x7fffffff;
        bool any_w = false;
        float ssum = 0.0f, psum = 0.0f;
        for (uint j = lane; j < C; j += 32) {
            int id = qids[row * C + j];
            float lq = qlogq[row * C + j];
            float u = x[id];
            bool kept = u >= cut && u > -INFINITY;
            float p = kept ? exp(u * inv_t - lz) : 0.0f;
            float w = max(W * p - exp(lq), 0.0f);
            float gn = -log(-log(uniform01(s0, s1, row, uint(id))));
            if (w > 0.0f) {
                any_w = true;
                float g = log(w) + lz + gn;
                if (g > rb || (g == rb && id < rix)) { rb = g; rix = id; }
            }
            if (kept) {   // for the empty-residual case: p on the support
                float g = u * inv_t + gn;
                if (g > pbest || (g == pbest && id < pix)) { pbest = g; pix = id; }
            }
            if (BLOCK) {   // masses over distinct support ids (padding repeats an id)
                bool first = true;
                for (uint jj = 0; jj < j; ++jj) first &= qids[row * C + jj] != id;
                if (first) { ssum += w; psum += p; }
            }
        }
        float m1 = simd_max(rb); rix = simd_min(rb == m1 ? rix : 0x7fffffff); rb = m1;
        float m2 = simd_max(pbest); pix = simd_min(pbest == m2 ? pix : 0x7fffffff);
        float bo = b + lwr;   // outside-support draw, scaled by W
        bool any = simd_any(any_w) || bo > -INFINITY;
        int pick;
        if (any) pick = (bo > rb || (bo == rb && ix < rix)) ? ix : rix;
        else pick = pix;   // no residual mass anywhere: draw from p
        if (BLOCK) {
            float ss = simd_sum(ssum), ps = simd_sum(psum);
            if (lane == 0) sres[row] = ss + W * max(1.0f - ps, 0.0f);
        }
        if (lane == 0) res[row] = pick;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int m = 0;
        if (BLOCK) {
            for (uint t = 1; t <= K; ++t) {
                float u = uniform01(s0, s1, 0xffffu, uint(V + t - 1));
                float h;
                if (t == K) h = exp(lw[K]);
                else {
                    float S = sres[t], den = S + 1.0f - exp(lw[t]);
                    h = den > 0.0f ? S / den : 1.0f;
                }
                if (u <= h) m = int(t);
            }
        } else {
            bool run = true;
            for (uint j = 0; j < K; ++j) {
                float r = lpat[j];
                float u = uniform01(s0, s1, 0xffffu, uint(V + j));
                bool acc = r >= 0.0f || log(u) < r;
                run = run && acc;
                m += run ? 1 : 0;
            }
        }
        int ok = 1;
        for (uint r = 0; r <= K; ++r) ok &= oks[r];
        packet[0] = m;
        for (uint j = 0; j < K; ++j) { packet[1 + j] = int(drafts[j]); packet[1 + K + j] = res[j]; }
        packet[1 + 2 * K] = res[K];
        packet[2 + 2 * K] = ok;
    }
"""

_K = {}
ACTIVE = [False]   # activate() ran: oMLX's stochastic verify goes through verify_packet when eligible
_SEED = {"n": 0, "base": None}
_SEED_LOCK = __import__("threading").Lock()


def _next_seed():
    # Per-cycle seed for the in-kernel counter RNG, built on the host (no GPU op).
    if _SEED["base"] is None:
        import os
        _SEED["base"] = int.from_bytes(os.urandom(8), "little")
    with _SEED_LOCK:                                # whole-cycle lanes draw from several threads
        _SEED["n"] += 1
        n = _SEED["n"]
    x = (_SEED["base"] + n * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31; x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF; x ^= x >> 27
    return [x & 0xFFFFFFFF, x >> 32]


def _kernels():
    if not _K:
        tmpl = dict(header=_HEADER)
        _K["hist"] = mx.fast.metal_kernel(name="ik_accept_hist", input_names=["lp", "params"],
                                          output_names=["hist"], source=_HIST,
                                          atomic_outputs=True, **tmpl)
        _K["gather"] = mx.fast.metal_kernel(name="ik_accept_gather",
                                            input_names=["lp", "hist", "params"],
                                            output_names=["cand", "cnt"], source=_GATHER, **tmpl)
        _K["sample"] = mx.fast.metal_kernel(
            name="ik_accept_sample",
            input_names=["lp", "hist", "cand", "cnt", "qids", "params", "seed"],
            output_names=["pz", "pb", "pidx", "cuts", "oks"], source=_SAMPLE, **tmpl)
        _K["finish"] = mx.fast.metal_kernel(
            name="ik_accept_finish",
            input_names=["lp", "pz", "pb", "pidx", "cuts", "oks", "drafts", "qids", "qlogq",
                         "params", "seed"],
            output_names=["packet"], source=_FINISH, **tmpl)
    return _K


def verify_packet(lp, drafts, qids, qlogq, top_p, temp, debug=False):
    """Packet like oMLX's _verify_stochastic: [m, drafts(k), residual draws(k), bonus, exact].

    lp (k+1, V) normalized target log-probs; drafts (k,); qids/qlogq (k, C) the drafts' sparse
    q (C <= 64)."""
    k = int(drafts.shape[0])
    rows, vocab = int(lp.shape[0]), int(lp.shape[1])
    C = int(qids.shape[1])
    lp = lp.astype(mx.float32)
    import math
    floor_lp = math.log(max(1.0 - float(top_p), 1e-30) / vocab) - 1.0
    params = mx.array([float(top_p), 1.0 / float(temp), floor_lp], dtype=mx.float32)
    seed = mx.array(_next_seed(), dtype=mx.uint32)
    t = [("V", vocab), ("NB", NB), ("TGS", TG), ("BITS", BITS), ("CAP", CAP), ("CAPT", CAPT)]
    K = _kernels()
    hist, = K["hist"](inputs=[lp, params], template=t, grid=(rows * NB * TG, 1, 1),
                      threadgroup=(TG, 1, 1), output_shapes=[(rows * (1 << BITS),)],
                      output_dtypes=[mx.float32], init_value=0)
    cand, cnt = K["gather"](inputs=[lp, hist, params], template=t,
                            grid=(rows * NB * TG, 1, 1), threadgroup=(TG, 1, 1),
                            output_shapes=[(rows * NB * CAPT,), (rows * NB,)],
                            output_dtypes=[mx.float32, mx.uint32])
    t2 = t + [("K", k), ("C", C)]
    t4 = t2 + [("BLOCK", int(BLOCK))]
    if qids.dtype != mx.int32:
        qids = qids.astype(mx.int32)
    pz, pb, pidx, cuts, oks = K["sample"](
        inputs=[lp, hist, cand, cnt, qids, params, seed], template=t2,
        grid=(rows * NB * TG, 1, 1), threadgroup=(TG, 1, 1),
        output_shapes=[(rows * NB,), (rows * NB,), (rows * NB,), (rows,), (rows,)],
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32, mx.int32])
    packet, = K["finish"](
        inputs=[lp, pz, pb, pidx, cuts, oks, drafts, qids, qlogq, params, seed],
        template=t4, grid=(32 * rows, 1, 1), threadgroup=(32 * rows, 1, 1),
        output_shapes=[(2 * k + 3,)], output_dtypes=[mx.int32])
    if debug:
        return packet, cuts, oks, pz.reshape(rows, NB).sum(axis=1), cnt
    return packet


def eligible(sampler, combined_lp, drafts, draft_accept_lps) -> bool:
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    k = int(drafts.shape[0])
    return (
        1 <= k <= 7
        and isinstance(draft_accept_lps, bg.SparseDraftQ)
        and bg._nucleus_verify_eligible(sampler, combined_lp.shape[-1])
        and int(combined_lp.shape[0]) == k + 1
        and len(draft_accept_lps) == k
        and int(draft_accept_lps.ids.shape[-1]) <= 64
    )


def activate() -> None:
    """Route oMLX's stochastic verify through verify_packet when eligible (sparse draft q,
    top-p-only target filter); anything else keeps oMLX's path, with the nucleus fast path
    allowed. Misses (exact=0) are redrawn densely by _settled_verify."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    import compat
    orig_verify = compat.verify_caller(bg._verify_stochastic)   # main drops allow_nucleus
    orig_settle = bg._settled_verify
    stats = {"n": 0, "miss": 0}

    def verify(sampler, combined_lp, drafts, draft_accept_lps, *, allow_nucleus=True):
        if eligible(sampler, combined_lp, drafts, draft_accept_lps):
            q = draft_accept_lps
            return verify_packet(combined_lp, drafts, q.ids, q.logq,
                                 float(sampler.top_p), float(sampler.temp))
        return orig_verify(sampler, combined_lp, drafts, draft_accept_lps, allow_nucleus=True)

    stats.update(acc=0, drafted=0)

    def settle(host, *a, **k):
        stats["n"] += 1
        stats["miss"] += 0 if host[-1] else 1
        out = orig_settle(host, *a, **k)
        stats["acc"] += int(out[0])
        stats["drafted"] += (len(out) - 2) // 2
        if stats["n"] % 2000 == 0:
            n = stats["n"]
            log.warning("inkling-kernels: accept kernel misses %d of %d (%.2f%%); accepted %.3f of "
                        "%.2f drafts per cycle (%.3f tokens per cycle)", stats["miss"], n,
                        100.0 * stats["miss"] / n, stats["acc"] / n, stats["drafted"] / n,
                        1.0 + stats["acc"] / n)
        return out

    bg._verify_stochastic = verify
    bg._settled_verify = settle
    ACTIVE[0] = True
    log.warning("inkling-kernels: acceptance kernels active%s", " (block verification)" if BLOCK else "")


# Batched acceptance (INKLING_ACCEPT_BATCH): the four kernels over B requests' rows in one launch each. Request
# r owns lp rows r*RQ .. r*RQ+RQ-1 (RQ = K + 1) and its own params (top-p, 1/T, floor), seed, drafts and sparse q;
# every row-local quantity uses the request-local row, so a request's packet equals verify_packet's with its seed.
_KB = {}


def _sub(src, pairs):
    for old, new, n in pairs:
        assert src.count(old) == n, (old, src.count(old))
        src = src.replace(old, new)
    return src


def _batch_kernels():
    if not _KB:
        tmpl = dict(header=_HEADER)
        hist = _sub(_HIST, [("    float floor_lp = params[2];\n", "    float floor_lp = params[3 * (row / RQ) + 2];\n", 1)])
        gather = _sub(_GATHER, [("    float top_p = params[0];\n", "    float top_p = params[3 * (row / RQ)];\n", 1)])
        sample = _sub(_SAMPLE, [
            ("    float top_p = params[0], inv_t = params[1];\n    uint s0 = seed[0], s1 = seed[1];\n",
             "    const uint req = row / RQ, lr = row % RQ;\n"
             "    float top_p = params[3 * req], inv_t = params[3 * req + 1];\n"
             "    uint s0 = seed[2 * req], s1 = seed[2 * req + 1];\n", 1),
            ("    bool draft_row = row < K;\n", "    bool draft_row = lr < K;\n", 1),
            ("sup[i] = draft_row ? qids[row * C + i] : -1;", "sup[i] = draft_row ? qids[(req * K + lr) * C + i] : -1;", 1),
            ("uniform01(s0, s1, row, i)", "uniform01(s0, s1, lr, i)", 1)])
        finish = _sub(_FINISH, [
            ("    uint tid = thread_position_in_threadgroup.x;\n",
             "    uint tid = thread_position_in_threadgroup.x;\n"
             "    const uint req = threadgroup_position_in_grid.x;\n"
             "    auto lpq = lp + ulong(req) * RQ * V;\n"
             "    auto pzq = pz + req * RQ * NB;\n"
             "    auto pbq = pb + req * RQ * NB;\n"
             "    auto pidxq = pidx + req * RQ * NB;\n"
             "    auto cutsq = cuts + req * RQ;\n"
             "    auto oksq = oks + req * RQ;\n"
             "    auto draftsq = drafts + req * K;\n"
             "    auto qidsq = qids + req * K * C;\n"
             "    auto qlogqq = qlogq + req * K * C;\n"
             "    auto pkq = packet + req * (2 * K + 3);\n", 1),
            ("    float inv_t = params[1];\n    uint s0 = seed[0], s1 = seed[1];\n",
             "    float inv_t = params[3 * req + 1];\n    uint s0 = seed[2 * req], s1 = seed[2 * req + 1];\n", 1),
            ("const device float* x = lp + row * V;", "const device float* x = lpq + row * V;", 1),
            ("zt += pz[g];", "zt += pzq[g];", 1),
            ("if (pb[g] > b || (pb[g] == b && pidx[g] < ix)) { b = pb[g]; ix = pidx[g]; }",
             "if (pbq[g] > b || (pbq[g] == b && pidxq[g] < ix)) { b = pbq[g]; ix = pidxq[g]; }", 1),
            ("cut = cuts[row];", "cut = cutsq[row];", 1),
            ("int(drafts[", "int(draftsq[", 2),
            ("qids[row * C + ", "qidsq[row * C + ", 3),
            ("qlogq[row * C + ", "qlogqq[row * C + ", 2),
            ("ok &= oks[r];", "ok &= oksq[r];", 1),
            ("packet[", "pkq[", 5)])
        _KB["hist"] = mx.fast.metal_kernel(name="ik_acceptb_hist", input_names=["lp", "params"], output_names=["hist"],
                                           source=hist, atomic_outputs=True, **tmpl)
        _KB["gather"] = mx.fast.metal_kernel(name="ik_acceptb_gather", input_names=["lp", "hist", "params"],
                                             output_names=["cand", "cnt"], source=gather, **tmpl)
        _KB["sample"] = mx.fast.metal_kernel(name="ik_acceptb_sample",
                                             input_names=["lp", "hist", "cand", "cnt", "qids", "params", "seed"],
                                             output_names=["pz", "pb", "pidx", "cuts", "oks"], source=sample, **tmpl)
        _KB["finish"] = mx.fast.metal_kernel(name="ik_acceptb_finish",
                                             input_names=["lp", "pz", "pb", "pidx", "cuts", "oks", "drafts", "qids",
                                                          "qlogq", "params", "seed"],
                                             output_names=["packet"], source=finish, **tmpl)
    return _KB


def verify_packets(lp, drafts, qids, qlogq, top_ps, temps, seeds=None):
    """verify_packet for B requests at once: lp (B, K+1, V) normalized target log-probs, drafts (B, K), qids / qlogq
    (B, K, C) sparse q, per-request top_ps / temps (host floats), seeds (B, 2) uint32 or fresh. Returns (B, 2K+3)."""
    import math
    b, rq, vocab = (int(v) for v in lp.shape)
    k = rq - 1
    C = int(qids.shape[-1])
    lp = lp.astype(mx.float32).reshape(b * rq, vocab)
    params = []
    for top_p, temp in zip(top_ps, temps):
        params += [float(top_p), 1.0 / float(temp), math.log(max(1.0 - float(top_p), 1e-30) / vocab) - 1.0]
    params = mx.array(params, dtype=mx.float32)
    if seeds is None:
        seeds = mx.array([v for _ in range(b) for v in _next_seed()], dtype=mx.uint32)
    seeds = seeds.reshape(-1)
    rows = b * rq
    t = [("V", vocab), ("NB", NB), ("TGS", TG), ("BITS", BITS), ("CAP", CAP), ("CAPT", CAPT), ("RQ", rq)]
    KB = _batch_kernels()
    hist, = KB["hist"](inputs=[lp, params], template=t, grid=(rows * NB * TG, 1, 1), threadgroup=(TG, 1, 1),
                       output_shapes=[(rows * (1 << BITS),)], output_dtypes=[mx.float32], init_value=0)
    cand, cnt = KB["gather"](inputs=[lp, hist, params], template=t, grid=(rows * NB * TG, 1, 1),
                             threadgroup=(TG, 1, 1), output_shapes=[(rows * NB * CAPT,), (rows * NB,)],
                             output_dtypes=[mx.float32, mx.uint32])
    t2 = t + [("K", k), ("C", C)]
    if qids.dtype != mx.int32:
        qids = qids.astype(mx.int32)
    pz, pb, pidx, cuts, oks = KB["sample"](
        inputs=[lp, hist, cand, cnt, qids, params, seeds], template=t2, grid=(rows * NB * TG, 1, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[(rows * NB,), (rows * NB,), (rows * NB,), (rows,), (rows,)],
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32, mx.int32])
    packet, = KB["finish"](
        inputs=[lp, pz, pb, pidx, cuts, oks, drafts.astype(mx.uint32), qids, qlogq.astype(mx.float32), params, seeds],
        template=t2 + [("BLOCK", int(BLOCK))], grid=(32 * rq * b, 1, 1), threadgroup=(32 * rq, 1, 1),
        output_shapes=[(b * (2 * k + 3),)], output_dtypes=[mx.int32])
    return packet.reshape(b, 2 * k + 3)
