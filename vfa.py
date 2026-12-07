"""Full-attention verify visits without the dense mask (INKLING_VATTN_FA=1).

vattn.verify_attention_sdpa builds an additive mask [1, HQ*L, 1, S] for each full-attention visit
(the relative bias for the last R keys, -inf past each row's own position, 0 elsewhere) and hands
it to oMLX's sdpa_decode. At 11k context it is 3-4 MB per visit and 91% zeros: building it costs
~28 us per call and reading it ~13 us inside the attention.

This is oMLX 0.8.3's own 2-pass decode kernel pair (omlx_sdpa_decode_2pass_1 / _2 from
omlx/custom_kernels/attention/csrc/sdpa_decode_kernels.h, Apache-2.0, Copyright the oMLX
authors; the original source is not included here) with one change: where
the kernel read the float mask for key i, it computes the same bf16 value from the compact rel
tensor [1, L, HQ, R] (or skips the key past the row's position), and q and the sinks are read in
place (no layout kernel). Same threadgroups, tiles, block count and arithmetic order as the
masked call on this GPU ('d' class), so the output is meant to be bit-identical (test_vfa.py).
"""

from __future__ import annotations

import os

import mlx.core as mx

ENABLED = os.environ.get("INKLING_VATTN_FA", "0") == "1"
_K: dict = {}
# The same kernels compiled as a native extension (native/vfa, tools/build_native.sh): with the
# oMLX build's compiler and kernel attributes; the metal_kernel pair below is ~16 us per call slower
#. INKLING_VFA_IMPL=metal forces the metal_kernel pair.
NATIVE = None
if ENABLED and os.environ.get("INKLING_VFA_IMPL", "native") == "native":
    import sys as _sys
    _lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "lib")
    if _lib not in _sys.path:
        _sys.path.insert(0, _lib)
    try:
        import _vfa_ext as NATIVE
        NATIVE.abi_probe(mx.zeros((1,)))
    except Exception as exc:  # noqa: BLE001 (missing build or ABI mismatch: the metal_kernel pair)
        import logging
        logging.getLogger("inkling_kernels").warning("inkling-kernels: native vfa unavailable (%r); "
                                                     "using the metal_kernel pair", exc)
        NATIVE = None

_HDR = """
template <typename T, int N>
inline void ld(thread T (&dst)[N], const device T* p) {
  if constexpr (N == 2 || N == 4) {
    *reinterpret_cast<thread vec<T, N>*>(dst) = *reinterpret_cast<const device vec<T, N>*>(p);
  } else {
    for (int i = 0; i < N; i++) dst[i] = p[i];
  }
}
"""

# omlx_sdpa_decode_2pass_1 with the float mask replaced by the relative bias (marked "rel:")
_P1 = """
  constexpr int BD = 32;
  constexpr int TK = 4;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = D / BD;
  typedef float U;
  const U FMIN = -3.4028234663852886e38f;          // Limits<float>::finite_min
  thread U q[qk_per_thread];
  thread U o[v_per_thread] = {0};

  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tidtg = thread_position_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int kv_head_idx = tid.x;
  const int block_idx = tid.z;
  const int gqa_factor = G * L;                     // queries per KV head (rows as heads)
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;   // = h * L + r
  const int hh = q_head_idx / L, rr = q_head_idx % L;
  const int o_offset = q_head_idx;
  const int N = nkeys[0];
  const int pos = N - L + rr;                       // rel: this row's own key position

  const int chunk = (N + BLOCKS - 1) / BLOCKS;
  const int k_start = block_idx * chunk;
  const int k_end = min(N, k_start + chunk);
  const int k_seq_stride = k_strides[2], v_seq_stride = v_strides[2];
  const device T* keys = k + kv_head_idx * k_strides[1] + k_start * k_seq_stride + simd_lid * qk_per_thread;
  const device T* values = v + kv_head_idx * v_strides[1] + k_start * v_seq_stride + simd_lid * v_per_thread;
  device float* outp = part + o_offset * BLOCKS * D + block_idx * D + simd_lid * v_per_thread;
  const device T* relp = rel + rr * rel_strides[1] + hh * rel_strides[2];

  {
    thread T qt[qk_per_thread];
    ld<T, qk_per_thread>(qt, qin + hh * qin_strides[1] + rr * qin_strides[2] + simd_lid * qk_per_thread);
    for (int i = 0; i < qk_per_thread; i++) q[i] = static_cast<U>(scale[0]) * static_cast<U>(qt[i]);
  }

  U max_score = FMIN;
  U sum_exp_score = 0;
  if (block_idx == 0) {
    max_score = static_cast<U>(sink[rr * sink_strides[1] + hh * sink_strides[2]]);
    sum_exp_score = 1;
  }

  int i = k_start;
  for (; i + TK <= k_end; i += TK) {
    thread T ks[TK][qk_per_thread];
    U scores[TK];
    bool use_key[TK];
    T mb[TK];                                         // rel: the mask's values for the tile
    const bool far = pos - (i + TK - 1) >= R;         // the whole tile past the relative window: mask 0
    if (far) {
      for (int t = 0; t < TK; t++) { mb[t] = T(0); use_key[t] = true; }
    } else {                                          // loaded unconditionally (clamped address)
      for (int t = 0; t < TK; t++) {
        const int dist = pos - (i + t);
        mb[t] = relp[clamp(dist, 0, R - 1) * rel_strides[3]];
        use_key[t] = dist >= 0;
        if (dist >= R) mb[t] = T(0);
      }
    }
    for (int t = 0; t < TK; t++) ld<T, qk_per_thread>(ks[t], keys + t * k_seq_stride);
    for (int t = 0; t < TK; t++) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) score += q[j] * static_cast<U>(ks[t][j]);
      score = simd_sum(score);
#if !NOREL
      if (use_key[t]) score += static_cast<U>(mb[t]);
#endif
      scores[t] = use_key[t] ? score : FMIN;
    }
    U tile_max = scores[0];
    for (int t = 1; t < TK; t++) tile_max = max(tile_max, scores[t]);
    U new_max = max(max_score, tile_max);
    thread T vs[TK][v_per_thread];
    for (int t = 0; t < TK; t++) ld<T, v_per_thread>(vs[t], values + t * v_seq_stride);
    if (new_max > max_score) {
      U factor = fast::exp(max_score - new_max);
      sum_exp_score *= factor;
      for (int j = 0; j < v_per_thread; j++) o[j] *= factor;
      max_score = new_max;
    }
    for (int t = 0; t < TK; t++) {
      U p = use_key[t] ? fast::exp(scores[t] - max_score) : U(0);
      sum_exp_score += p;
      for (int j = 0; j < v_per_thread; j++) o[j] += p * static_cast<U>(vs[t][j]);
    }
    keys += TK * k_seq_stride;
    values += TK * v_seq_stride;
  }
  for (; i < k_end; i++) {
    const int dist = pos - i;
    if (dist >= 0) {
      thread T kk[qk_per_thread];
      ld<T, qk_per_thread>(kk, keys);
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) score += q[j] * static_cast<U>(kk[j]);
      score = simd_sum(score);
      score += dist < R ? static_cast<U>(relp[dist * rel_strides[3]]) : U(0);
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
      thread T vt[v_per_thread];
      ld<T, v_per_thread>(vt, values);
      for (int j = 0; j < v_per_thread; j++) o[j] = o[j] * factor + exp_score * static_cast<U>(vt[j]);
    }
    keys += k_seq_stride;
    values += v_seq_stride;
  }
  if (simd_lid == 0) {
    psum[o_offset * BLOCKS + block_idx] = sum_exp_score;
    pmax[o_offset * BLOCKS + block_idx] = max_score;
  }
  for (int j = 0; j < v_per_thread; j++) outp[j] = o[j];
"""

# omlx_sdpa_decode_2pass_2, verbatim apart from names
_P2 = """
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;
  typedef float U;
  thread U o[elem_per_thread] = {0};
  threadgroup U outputs[BN * BD];
  const uint3 tid = threadgroup_position_in_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int q_offset = tid.x;
  const device float* partials = part + q_offset * BLOCKS * D + simd_gid * D + simd_lid * elem_per_thread;
  const device float* sums = psum + q_offset * BLOCKS;
  const device float* maxs = pmax + q_offset * BLOCKS;
  device T* outp = out + q_offset * D + simd_gid * elem_per_thread;
  U sum_exp_score = 0.0;
  U max_score = -3.4028234663852886e38f;
  for (int b = 0; b < BLOCKS / BN; ++b) max_score = max(max_score, maxs[simd_lid + BN * b]);
  max_score = simd_max(max_score);
  for (int b = 0; b < BLOCKS / BN; ++b) {
    U factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sums[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);
  for (int b = 0; b < BLOCKS / BN; ++b) {
    U factor = fast::exp(maxs[simd_gid] - max_score);
    for (int i = 0; i < elem_per_thread; i++) o[i] += factor * partials[i];
    maxs += BN;
    sums += BN;
    partials += BN * D;
  }
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) outp[i] = static_cast<T>(o[i]);
  }
"""


def _kernels():
    if not _K:
        _K["p1"] = mx.fast.metal_kernel(name="ik_vfa_omlx_2pass_1",
                                        input_names=["qin", "k", "v", "rel", "sink", "nkeys", "scale"],
                                        output_names=["part", "psum", "pmax"], source=_P1,
                                        header="#define NOREL %d\n" % int(os.environ.get("INKLING_VFA_NOREL", "0")) + _HDR,
                                        ensure_row_contiguous=False)
        _K["p2"] = mx.fast.metal_kernel(name="ik_vfa_omlx_2pass_2", input_names=["part", "psum", "pmax"],
                                        output_names=["out"], source=_P2)
    return _K["p1"], _K["p2"]


def blocks(n: int) -> int:
    """oMLX's 2-pass block count on 'd'-class GPUs (sdpa_decode.cpp)."""
    b = (((n + 255) // 256 + 31) // 32) * 32
    return min(256, max(64 if n >= 4096 else 32, b))


def ok(q, k, window) -> bool:
    """Where the masked call runs oMLX's 2-pass kernel ('d' GPU: GQA with >= 1024 keys)."""
    _, hq, L, d = q.shape
    hkv, S = int(k.shape[1]), int(k.shape[2])
    return (ENABLED and not window and d == 128 and int(k.shape[3]) == 128 and hkv < hq and hq % hkv == 0
            and (hq // hkv) * L <= 32 and S >= 1024 and q.dtype == mx.bfloat16 and k.dtype == mx.bfloat16)


def attention(q, k, v, rel, sink, scale):
    """q [1, HQ, L, 128], k / v [1, HKV, S, 128], rel [1, L, HQ, R], sink [1, L, HQ] (strided views
    allowed, last axis contiguous). Returns [1, HQ, L, 128] as vattn.verify_attention_sdpa does."""
    if NATIVE is not None:
        return NATIVE.vfa(q, k, v, rel, sink, float(scale))
    _, hq, L, d = q.shape
    hkv, S = int(k.shape[1]), int(k.shape[2])
    g = hq // hkv
    nb = blocks(S)
    p1, p2 = _kernels()
    sc = _K.get(("scale", float(scale)))
    if sc is None:
        sc = _K[("scale", float(scale))] = mx.array([scale], dtype=mx.float32)
    part, psum, pmax = p1(
        inputs=[q, k, v, rel, sink, mx.array([S], dtype=mx.int32), sc],
        template=[("T", q.dtype), ("D", d), ("G", g), ("L", L), ("R", int(rel.shape[-1])), ("BLOCKS", nb)],
        grid=(hkv * 32, g * L, nb), threadgroup=(32, g * L, 1),
        output_shapes=[(hq * L * nb * d,), (hq * L * nb,), (hq * L * nb,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    out = p2(inputs=[part, psum, pmax], template=[("T", q.dtype), ("D", d), ("BLOCKS", nb)],
             grid=(hq * L * 1024, 1, 1), threadgroup=(1024, 1, 1),
             output_shapes=[(hq * L, d)], output_dtypes=[q.dtype])[0]
    return out.reshape(1, hq, L, d)
