"""Attention over a packed KV cache, in place (NOTES.md, "the packed KV cache"; kvpack.py's decode and verify path).

`attention(q, kv, rel, sink, scale)` is a full-attention layer visit for decode-sized query blocks (1-16 rows)
over a `kvcore.PackedKV` in its packed state: records [0, P) and the exact bf16 tail [P, S), which already holds
the block's own rows. Three dispatches:

  1. the packed part: a tensor-unit kernel over the records. No relative bias and no causal test: the tail is at
     least `rel_extent` rows, so the band and the block's own rows never reach a record.
  2. the tail part: oMLX's bf16 flash-decode part kernel on the tail alone (bias band, causal limits per row).
  3. oMLX's fold over the chunk partials of both (read as two arrays), starting from the sinks.

The packed part is oMLX 0.8.5's 8-bit tensor-unit decode kernel (`_Q8_NAX_PART_SOURCE` in
omlx/patches/inkling2/kernels.py, Apache-2.0, Copyright the oMLX authors) with its staging replaced: where that
kernel turned four int8 codes into four halves and scaled a key's scores by the key's norm, this one decodes four
values of a record (t4: nibbles x the block's E4M3 scale x the vector's exponent; fp8: E4M3 codes x the block's
power of two; i8: bytes x the block's fp16 scale) into the halves the matmul reads. Same threadgroups, lane
layout and online softmax; keys are tiled forward by absolute position, 32 to a tile, CHUNK to a partial.

Keys per partial and the fold (INKLING_KV_CHUNK=auto). A threadgroup walks its chunk of keys one
32-key tile after the other, so a visit cannot finish sooner than one chunk takes, however few keys there are: with
1,024 keys per partial (oMLX's choice, and the default here) that is ~0.24 ms for the records and ~0.23 ms for the
1,024-row tail, where the work itself is ~0.1 ms at 33k keys. And oMLX's fold has one simdgroup per output row read
that row's partials one after the other, each read waiting ~0.4 us for memory: 0.06 ms at 128 partials, 0.34 ms at
720 (a 738k-token context). With `auto` the records have 128 keys per partial up to 24k records (reached only with
INKLING_KV_PACK_MIN under its default), 256 up to 48k, 512 up to 96k and 1,024 beyond (about 128 partials or more), the tail 128 up to 96k records (beyond, the GPU is busy with the records
and more tail threadgroups only compete with them), and the fold shares a row's partials out among up to 32
simdgroups and joins their results (`_FOLD_TREE`). The sums are the same; their order, and so the float rounding, is
not. Inside the model a verify block's 8 full-attention visits go from 2.26 to 0.97 ms at 36k tokens.

Requires the M5 tensor units (Metal Performance Primitives); `supported()` says whether a call can run here.
"""
from __future__ import annotations

import os

import mlx.core as mx

from omlx.patches.inkling2 import kernels as KN

CHUNK = 1024
_CHUNK_ENV = os.environ.get("INKLING_KV_CHUNK", "")
AUTO = _CHUNK_ENV == "auto"                      # records by their number, the tail 128
REC_CHUNK = int(_CHUNK_ENV) if _CHUNK_ENV.isdigit() else 0          # a number: that many keys per partial (research)
TAIL_CHUNK = int(os.environ.get("INKLING_KV_TAIL_CHUNK", "0") or 0)  # 0: 128 with auto, else oMLX's
# The fold: "serial" is oMLX's (one simdgroup per output row reads the partials one after the other); "tree" shares a
# row's partials out among up to 32 simdgroups and joins their results (same sums, other rounding).
FOLD = os.environ.get("INKLING_KV_FOLD", "") or ("tree" if AUTO else "serial")
FOLD_MAX = 2048                                 # partials the tree fold holds weights for; more: the serial one


def rec_chunk(P: int) -> int:
    """Keys per partial of the records kernel for P records."""
    if REC_CHUNK:
        return REC_CHUNK
    if not AUTO:
        return CHUNK
    return 128 if P <= 24 * 1024 else 256 if P <= 48 * 1024 else 512 if P <= 96 * 1024 else 1024


def tail_chunk(P: int = 0) -> int:
    """Keys per partial of the tail kernel next to P records. Small chunks only where the records finish sooner
    than a 1,024-key chunk takes: from ~100k records the GPU is busy with them, and more tail threadgroups cost
    more than they save (187k tokens: +0.3 ms per block with 128)."""
    return TAIL_CHUNK or (128 if AUTO and P <= 96 * 1024 else KN._DECODE_CHUNK)

_HEADER = KN._MPP_HEADER + """
inline float ik_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
// four values of a record, dims blk * 16 + fn .. + 3, as the halves attention reads
template <int F>
inline half4 ik_stage(const device uint8_t* r, int blk, int fn, const device float* tab) {
    if (F == 0) {            // t4: 2 bytes of nibbles, the block's E4M3 scale, the vector's exponent
        const uint w = uint(*(const device ushort*)(r + blk * 8 + (fn >> 1)));
        int ev = int(r[72]);
        ev = ev > 127 ? ev - 256 : ev;
        const float s = tab[16 + uint(r[64 + blk])] * ik_pow2(ev);
        return half4(float4(tab[w & 15u], tab[(w >> 4) & 15u], tab[(w >> 8) & 15u], tab[w >> 12]) * s);
    } else if (F == 1) {     // fp8: 4 E4M3 codes, the block-of-32's power of two
        const uint w = *(const device uint*)(r + blk * 16 + fn);
        const float s = ik_pow2(int(r[128 + (blk >> 1)]) - 127);
        float4 x = float4(tab[16 + (w & 127u)], tab[16 + ((w >> 8) & 127u)], tab[16 + ((w >> 16) & 127u)],
                          tab[16 + ((w >> 24) & 127u)]) * s;
        return half4(select(x, -x, bool4((w & 0x80u) != 0u, (w & 0x8000u) != 0u, (w & 0x800000u) != 0u,
                                           (w & 0x80000000u) != 0u)));
    } else {                 // i8: 4 signed bytes, the block-of-32's fp16 scale
        const uint w = *(const device uint*)(r + blk * 16 + fn);
        const float s = float(*(const device half*)(r + 128 + 2 * (blk >> 1)));
        return half4(float4(as_type<char4>(w)) * s);
    }
}
"""

_PART = """
    constexpr int BK = 32;
    constexpr float LOG2E = 1.4426950408889634f;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int chunk = threadgroup_position_in_grid.x;
    const int hk = threadgroup_position_in_grid.y;
    const int L = dims[0];
    const int P = dims[1];
    const int NS = dims[2];
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const float qscale = scale[0] * LOG2E;
    const int d_begin = chunk * CHUNK;
    const int d_end = min(d_begin + CHUNK, P);

    bool rok[2];
    int rpos[2];
    int rh[2];
    for (short i = 0; i < 2; ++i) {
        const int rr = int(sg) * 16 + fm + i * 8;
        rok[i] = rr < L * G;
        rpos[i] = rok[i] ? rr / G : 0;
        rh[i] = hk * G + (rok[i] ? rr % G : 0);
    }

    constexpr int LDQ = D + 8;
    threadgroup half Qs[NF * 16 * LDQ];
    {
        threadgroup half* qd = Qs + int(sg) * 16 * LDQ;
        for (int c = lane; c < 16 * D; c += 32) {
            const int r = c / D;
            const int col = c % D;
            const int rr = int(sg) * 16 + r;
            float qv = 0.0f;
            if (rr < L * G) {
                qv = float(q[(hk * G + rr % G) * q_strides[1] + (rr / G) * q_strides[2] + col * q_strides[3]]);
            }
            qd[r * LDQ + col] = half(qv);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup half* q0 = Qs + (int(sg) * 16 + fm) * LDQ + fn;
    const threadgroup half* q1 = q0 + 8 * LDQ;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto pa = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
    using PA = metal::remove_addrspace_t<decltype(pa)>;
    using PB = metal::remove_addrspace_t<decltype(pb)>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<PA, PB, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<PA, PB, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<PA, PB, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<PA, PB, float>();
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f;
    }
    auto qa = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
    auto kb = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
    using QA = metal::remove_addrspace_t<decltype(qa)>;
    using KB = metal::remove_addrspace_t<decltype(kb)>;
    auto sc = qk_op.template get_destination_cooperative_tensor<QA, KB, float>();

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    const device uint8_t* kbase = (const device uint8_t*)k + hk * k_strides[1];
    const device uint8_t* vbase = (const device uint8_t*)v + hk * v_strides[1];
    const size_t kst = k_strides[2];
    const size_t vst = v_strides[2];
    const bool sg_live = int(sg) * 16 < L * G;

    // Slot r of a tile is key d0 + r; a slot past the chunk's end reads the last record and is masked out.
    for (int d0 = d_begin; d0 < d_end && sg_live; d0 += BK) {
        const device uint8_t* kr[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                kr[tn][i] = kbase + size_t(min(d0 + tn * 16 + fm + i * 8, P - 1)) * kst;
            }
        }
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (short kk = 0; kk < D / 16; ++kk) {
            const half4 qv0 = *(const threadgroup half4*)(q0 + kk * 16);
            const half4 qv1 = *(const threadgroup half4*)(q1 + kk * 16);
            for (short j = 0; j < 4; ++j) {
                qa[j] = qv0[j];
                qa[4 + j] = qv1[j];
            }
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const half4 kv4 = ik_stage<KF>(kr[tn][i], kk, fn, ktab);
                    for (short j = 0; j < 4; ++j) {
                        kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                }
            }
            qk_op.run(qa, kb, sc);
        }

        float s[2][2][4];
        bool ok[2][4];
        float rmax[2] = {-INFINITY, -INFINITY};
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const bool kvalid = d0 + tn * 16 + fn + j < d_end;
                ok[tn][j] = kvalid;
                for (short i = 0; i < 2; ++i) {
                    const float x = float(sc[tn * 8 + i * 4 + j]) * qscale;
                    s[tn][i][j] = x;
                    rmax[i] = kvalid ? max(rmax[i], x) : rmax[i];
                }
            }
        }
        float factor[2];
        float mnew[2];
        float rs[2] = {0.0f, 0.0f};
        for (short i = 0; i < 2; ++i) {
            rmax[i] = max(rmax[i], simd_shuffle_xor(rmax[i], ushort(1)));
            rmax[i] = max(rmax[i], simd_shuffle_xor(rmax[i], ushort(8)));
            mnew[i] = max(m_run[i], rmax[i]);
            factor[i] = m_run[i] == -INFINITY ? 0.0f : exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }

        for (short ks16 = 0; ks16 < 2; ++ks16) {
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float p = ok[ks16][j] ? exp2(s[ks16][i][j] - mnew[i]) : 0.0f;
                    rs[i] += p;
                    pa[i * 4 + j] = half(p);
                }
            }
            const device uint8_t* v0 = vbase + size_t(min(d0 + ks16 * 16 + fm, P - 1)) * vst;
            const device uint8_t* v1 = vbase + size_t(min(d0 + ks16 * 16 + fm + 8, P - 1)) * vst;
            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    const half4 a = ik_stage<VF>(v0, np * 2 + tn, fn, vtab);
                    const half4 c = ik_stage<VF>(v1, np * 2 + tn, fn, vtab);
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = a[j];
                        pb[tn * 8 + 4 + j] = c[j];
                    }
                }
                if (np == 0) pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else pv_op.run(pa, pb, o3);
            }
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
            l_run[i] = l_run[i] * factor[i] + rs[i];
        }
    }

    for (short i = 0; i < 2; ++i) {
        if (!rok[i]) {
            continue;
        }
        const size_t slot = ((size_t)rh[i] * L + rpos[i]) * NS + chunk;
        if (fn == 0) {
            part_m[slot] = m_run[i] == -INFINITY ? 0.0f : m_run[i];
            part_l[slot] = l_run[i];
        }
        device float* op = part_o + slot * D + fn;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                op[tn * 16 + j] = o0[e];
                op[32 + tn * 16 + j] = o1[e];
                op[64 + tn * 16 + j] = o2[e];
                op[96 + tn * 16 + j] = o3[e];
            }
        }
    }
"""
_K = {}
_SCALE = {}


_INTS = {}


def _ints(*v):
    """A small int32 array, cached (dims change only when rows are packed or the block length changes)."""
    a = _INTS.get(v)
    if a is None:
        if len(_INTS) > 256:
            _INTS.clear()
        a = _INTS[v] = mx.array(list(v), dtype=mx.int32)
    return a


def _scale(scale):
    s = _SCALE.get(float(scale))
    if s is None:
        s = _SCALE[float(scale)] = mx.array([scale], dtype=mx.float32)
    return s


def supported(q, kv) -> bool:
    """A decode-sized bf16 block over a packed cache whose formats have a stager, on a GPU with tensor units."""
    hq, length, d = q.shape[1], q.shape[2], q.shape[3]
    return (q.shape[0] == 1 and d == 128 and q.dtype == mx.bfloat16 and kv.packed and kv.kc.stage_id >= 0
            and kv.vc.stage_id >= 0 and hq % 8 == 0 and max(length, 16) * (hq // 8) <= 7 * 16
            and KN.is_nax_available() and KN._use_flash_decode(q, kv.tk))


def packed_parts(q, kv, scale):
    """Chunk partials of the records: (part_o [1, HQ, L, ns, D], part_m, part_l [1, HQ, L, ns]), log2 domain."""
    _, hq, length, d = q.shape
    hkv, P = kv.pk.shape[1], kv.P
    g = hq // hkv
    chunk = rec_chunk(P)
    ns = -(-P // chunk)
    nf = -(-(length * g) // 16)
    if "part" not in _K:
        _K["part"] = mx.fast.metal_kernel(name="ik_kvattn_part", input_names=["q", "k", "v", "ktab", "vtab", "dims", "scale"],
                                          output_names=["part_o", "part_m", "part_l"], header=_HEADER, source=_PART,
                                          ensure_row_contiguous=False)
    return _K["part"](
        inputs=[q, kv.pk, kv.pv, kv.kc.stage_tab(), kv.vc.stage_tab(), _ints(length, P, ns), _scale(scale)],
        template=[("D", d), ("G", g), ("CHUNK", chunk), ("NF", nf), ("KF", kv.kc.stage_id), ("VF", kv.vc.stage_id)],
        grid=(ns * nf * 32, hkv, 1), threadgroup=(nf * 32, 1, 1),
        output_shapes=[(1, hq, length, ns, d), (1, hq, length, ns), (1, hq, length, ns)],
        output_dtypes=[mx.float32, mx.float32, mx.float32]), ns


def tail_parts(q, k, v, rel, scale, P=0):
    """oMLX's bf16 flash-decode part kernel on the tail alone (KN._flash_decode without its fold); P: the records
    beside it (for the chunk size)."""
    b, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    g = hq // hkv
    shared = length > 1 and length * g <= 8 * KN._VERIFY_MAX_ROW_GROUPS
    part = KN._bf16_part("rows" if shared else "part")
    chunk = tail_chunk(P)
    ns = max(1, -(-s // chunk))
    if shared:
        groups = -(-(length * g) // 8)
        blocks = -(-groups // KN._VERIFY_GROUPS_PER_TG)
        nsg = max(-(-groups // blocks), KN._DECODE_STAGERS)
    else:
        nsg, blocks = max(-(-g // 8), KN._DECODE_STAGERS), length
    return part(
        inputs=[q, k, v, mx.contiguous(rel), _ints(length, s, ns, *([0] * b)), _scale(scale)],
        template=[("T", q.dtype), ("IS_BF16", q.dtype == mx.bfloat16), ("D", d), ("HQ", hq), ("G", g), ("R", rel.shape[-1]),
                  ("WINDOW", 0), ("CHUNK", chunk), ("NSG", nsg), ("RAGGED", False)],
        grid=(ns * nsg * 32, hkv * blocks, b), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(b, hq, length, ns, d), (b, hq, length, ns), (b, hq, length, ns)],
        output_dtypes=[mx.float32, mx.float32, mx.float32]), ns


def _fold2():
    """oMLX's fold (the online softmax over chunk partials, from the sinks) reading two sets of partials, the
    records' and the tail's, so that they need not be concatenated: KN._DECODE_FOLD_SOURCE with three edits."""
    if "fold" not in _K:
        src = KN._DECODE_FOLD_SOURCE
        for old, new in (
            ("    const size_t base = (size_t)row * NS;\n    for (int c = 0; c < NS; ++c) {\n        const float lc = part_l[base + c];\n",
             "    const int NT = fdims[2];\n    for (int c = 0; c < NS + NT; ++c) {\n        const bool tl_ = c >= NS;\n"
             "        const size_t at = tl_ ? (size_t)row * NT + (c - NS) : (size_t)row * NS + c;\n"
             "        const float lc = tl_ ? tail_l[at] : part_l[at];\n"),
            ("        const float mc = part_m[base + c];\n", "        const float mc = tl_ ? tail_m[at] : part_m[at];\n"),
            ("        const device float* po = part_o + (base + c) * D;\n",
             "        const device float* po = (tl_ ? tail_o : part_o) + at * D;\n"),
        ):
            assert src.count(old) == 1, old
            src = src.replace(old, new)
        _K["fold"] = mx.fast.metal_kernel(name="ik_kvattn_fold",
                                          input_names=["part_o", "part_m", "part_l", "tail_o", "tail_m", "tail_l", "sink", "fdims"],
                                          output_names=["out"], source=src, ensure_row_contiguous=False)
    return _K["fold"]


_FOLD_TREE = """
    constexpr float LOG2E = 1.4426950408889634f;
    const int L = fdims[0];
    const int NS = fdims[1];
    const int NT = fdims[2];
    const int NA = NS + NT;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int row = threadgroup_position_in_grid.x;
    const int pos = row % L;
    const int h = (row / L) % HQ;
    const int b = row / (L * HQ);
    threadgroup float W[MAXN];          // a partial's weight against its simdgroup's largest exponent
    threadgroup float SM[K];            // per simdgroup: largest exponent, denominator, weighted sum
    threadgroup float SL[K];
    threadgroup float SO[K * 128];
    const size_t bp = (size_t)row * NS;
    const size_t bt = (size_t)row * NT;
    const int per = (NA + K - 1) / K;
    const int c0 = int(sg) * per;
    const int c1 = min(c0 + per, NA);
    // 1. this simdgroup's share of the partials: the largest exponent (each lane reads every 32nd partial) ...
    float m = -INFINITY;
    for (int c = c0 + int(lane); c < c1; c += 32) {
        const bool tl = c >= NS;
        const float lc = tl ? tail_l[bt + (c - NS)] : part_l[bp + c];
        const float mc = tl ? tail_m[bt + (c - NS)] : part_m[bp + c];
        m = lc > 0.0f ? max(m, mc) : m;
    }
    m = simd_max(m);
    // ... every partial's weight against it and the denominator ...
    float l = 0.0f;
    for (int c = c0 + int(lane); c < c1; c += 32) {
        const bool tl = c >= NS;
        const float lc = tl ? tail_l[bt + (c - NS)] : part_l[bp + c];
        const float mc = tl ? tail_m[bt + (c - NS)] : part_m[bp + c];
        const float w = lc > 0.0f ? precise::exp2(mc - m) : 0.0f;
        W[c] = w;
        l += lc > 0.0f ? lc * w : 0.0f;
    }
    l = simd_sum(l);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // ... and the weighted sum of the outputs, a lane owning 4 neighbouring values (one 16-byte read per partial).
    float4 o = float4(0.0f);
    for (int c = c0; c < c1; ++c) {
        const bool tl = c >= NS;
        const device float* po = tl ? tail_o + (bt + (c - NS)) * 128 : part_o + (bp + c) * 128;
        o += float4(*(const device packed_float4*)(po + int(lane) * 4)) * W[c];
    }
    if (lane == 0) {
        SM[sg] = m;
        SL[sg] = l;
    }
    *(threadgroup packed_float4*)(SO + int(sg) * 128 + int(lane) * 4) = packed_float4(o);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 2. the first simdgroup joins the K results and the sink
    if (sg == 0) {
        const float ms = float(sink[b * sink_strides[0] + pos * sink_strides[1] + h * sink_strides[2]]) * LOG2E;
        float mt = ms;
        for (int g = 0; g < K; ++g) {
            mt = SL[g] > 0.0f ? max(mt, SM[g]) : mt;
        }
        float lt = precise::exp2(ms - mt);
        float4 ot = float4(0.0f);
        for (int g = 0; g < K; ++g) {
            if (SL[g] > 0.0f) {
                const float f = precise::exp2(SM[g] - mt);
                lt += SL[g] * f;
                ot += float4(*(const threadgroup packed_float4*)(SO + g * 128 + int(lane) * 4)) * f;
            }
        }
        const float4 r = ot / lt;
        for (int j = 0; j < 4; ++j) {
            out[(size_t)row * 128 + int(lane) * 4 + j] = T(r[j]);
        }
    }
"""
FOLD_K = int(os.environ.get("INKLING_KV_FOLD_K", "0") or 0)       # simdgroups per output row; 0: by the number of partials


def _fold_tree():
    if "fold_tree" not in _K:
        _K["fold_tree"] = mx.fast.metal_kernel(name="ik_kvattn_fold_tree",
                                               input_names=["part_o", "part_m", "part_l", "tail_o", "tail_m", "tail_l", "sink", "fdims"],
                                               output_names=["out"], source=_FOLD_TREE, ensure_row_contiguous=False)
    return _K["fold_tree"]


def fold(po, pm, pl, ns_p, to, tm, tl, ns_t, sink, q):
    """The visit's output from the records' and the tail's partials, starting from the sinks."""
    b, hq, length, d = q.shape
    na = ns_p + ns_t
    if FOLD == "tree" and na <= FOLD_MAX and d == 128:
        # A simdgroup reads its partials one after the other and each read waits ~0.4 us for memory, so the row's
        # partials are shared out among K simdgroups, about 8 each, at most 32 (1,024 threads per threadgroup).
        k = FOLD_K or min(32, max(4, 1 << (max(na - 1, 1) // 8).bit_length()))
        return _fold_tree()(inputs=[po, pm, pl, to, tm, tl, sink, _ints(length, ns_p, ns_t)],
                            template=[("T", q.dtype), ("HQ", hq), ("K", k), ("MAXN", FOLD_MAX)],
                            grid=(b * hq * length * k * 32, 1, 1), threadgroup=(k * 32, 1, 1),
                            output_shapes=[(b, hq, length, d)], output_dtypes=[q.dtype])[0]
    return _fold2()(inputs=[po, pm, pl, to, tm, tl, sink, _ints(length, ns_p, ns_t)], template=[("T", q.dtype), ("D", d), ("HQ", hq)],
                    grid=(b * hq * length * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(b, hq, length, d)], output_dtypes=[q.dtype])[0]


def attention(q, kv, rel, sink, scale):
    """q [1, HQ, L, 128] (bf16); kv a PackedKV whose tail already holds the block's L rows (kv.append);
    rel [1, L, HQ, R]; sink [1, L, HQ]. Returns [1, HQ, L, 128]."""
    b, hq, length, d = q.shape
    tk, tv = kv.tk[..., :kv.T, :], kv.tv[..., :kv.T, :]
    if kv.P == 0:
        return KN.gqa_flash_decode_attention(q, tk, tv, rel, sink, scale=scale, window=0)
    if kv.T - length < rel.shape[-1]:       # the band would reach a record (after an explicit trim): the slow read
        k, v = kv.fetch()
        return KN.gqa_flash_decode_attention(q, k, v, rel, sink, scale=scale, window=0)
    (po, pm, pl), ns_p = packed_parts(q, kv, scale)
    (to, tm, tl), ns_t = tail_parts(q, tk, tv, rel, scale, kv.P)
    return fold(po, pm, pl, ns_p, to, tm, tl, ns_t, sink, q)


_ORIG = {}


def install(model) -> int:
    """Route full-attention visits whose cache is a packed PackedKV (storage only) through attention(), and prefill
    blocks through kvprefill.attention(). Research harness only: the server integration is milestone M4."""
    import kvcore
    import kvprefill
    from omlx.patches.inkling2 import model as M

    if "attend" in _ORIG:
        return 0
    orig = _ORIG["attend"] = M.Inkling2Attention.attend

    def attend(self, q, k, v, rel, sink, kv, state=None):
        if (type(kv) is kvcore.PackedKV and not kv.mirror and not self.window
                and (kv.packed or kv.offset >= kv.pack_min)):
            kv.append(k, v)
            if q.shape[2] <= 16 and supported(q, kv):
                return attention(q, kv, rel, sink, self.scale)
            if q.shape[2] > 16 and kvprefill.supported(q, kv):                # a prefill block (M3)
                return kvprefill.attention(q, kv, rel, sink, self.scale)
            k, v = kv.fetch()
            out = self._long_attention(q, k, v, rel, sink, None)
            return out if out is not None else KN.banded_sink_attention(q, k, v, rel, sink, scale=self.scale, window=self.window)
        return orig(self, q, k, v, rel, sink, kv, state)

    M.Inkling2Attention.attend = attend
    return 1
