// SPDX-License-Identifier: Apache-2.0
// Derived from oMLX 0.8.3 omlx/custom_kernels/attention/csrc/sdpa_decode_kernels.h (Apache-2.0;
// Copyright the oMLX authors; Copyright 2024 Apple Inc.): omlx_sdpa_decode_2pass_1 / _2 with the
// float mask replaced by the compact relative bias of an Inkling 2 full-attention verify visit
// (lines marked "ik:"); everything else as in oMLX, so the output equals the masked call bit for bit.

#include <metal_simdgroup>

using namespace metal;

constant int blocks [[function_constant(26)]];

// Load N contiguous elements of type T with as few (and as wide) loads as
// possible. The address must be aligned to N * sizeof(T) bytes (capped at 16
// byte transactions), which the caller guarantees via the stride checks in
// scaled_dot_product_attention.cpp.
template <typename T, int N>
inline void load_vec(thread T (&dst)[N], const device T* p) {
  if constexpr (N == 2 || N == 4) {
    *reinterpret_cast<thread vec<T, N>*>(dst) =
        *reinterpret_cast<const device vec<T, N>*>(p);
  } else if constexpr (N == 8 && sizeof(T) == 2) {
    *reinterpret_cast<thread vec<T, 8>*>(dst) =
        *reinterpret_cast<const device vec<T, 8>*>(p);
  } else if constexpr (N == 8) {
    *reinterpret_cast<thread vec<T, 4>*>(dst) =
        *reinterpret_cast<const device vec<T, 4>*>(p);
    *reinterpret_cast<thread vec<T, 4>*>(dst + 4) =
        *reinterpret_cast<const device vec<T, 4>*>(p + 4);
  } else {
#pragma unroll
    for (int i = 0; i < N; i++) {
      dst[i] = p[i];
    }
  }
}

// The host dispatches 32 SIMD groups. Declare that size so register allocation
// does not lower the pipeline's maximum below the 1024-thread launch.

template <typename T, int D, int V = D>
[[kernel, max_total_threads_per_threadgroup(1024)]] void ik_vfa_2pass_1(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant int& N [[buffer(7)]],
    const constant size_t& k_head_stride [[buffer(8)]],
    const constant size_t& k_seq_stride [[buffer(9)]],
    const constant size_t& v_head_stride [[buffer(10)]],
    const constant size_t& v_seq_stride [[buffer(11)]],
    const constant float& scale [[buffer(12)]],
    const device T* rel [[buffer(13)]],             // ik: [1, L, HQ, R] relative bias
    const device T* sinks [[buffer(14)]],           // ik: [1, L, HQ]
    const constant int* prm [[buffer(15)]],         // ik: q_h, q_r, rel_r, rel_h, rel_d, sink_r, sink_h strides; L; R
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BD = 32;
  // Keys are processed in tiles of TK so the online softmax update (max, exp
  // and rescale of the accumulator) happens once per tile instead of per key.
  constexpr int TK = 4;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;

  typedef float U;

  thread U q[qk_per_thread];
  thread U o[v_per_thread] = {0};

  // Adjust positions
  const int kv_head_idx = tid.x;
  const int batch_idx = tid.y;
  const int block_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int q_seq_len = tptg.z;
  const int q_seq_idx = tidtg.z;
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * gqa_factor;
  const int q_batch_head_idx = (batch_idx * num_q_heads + q_head_idx);
  const int o_offset = q_batch_head_idx * q_seq_len + q_seq_idx;
  // ik: rows as heads, q_head_idx = h * L + r; q, rel and sinks read in place through their strides
  const int L = prm[7], R = prm[8];
  const int hh = q_head_idx / L, rr = q_head_idx % L;
  const int pos = N - L + rr;                         // this row's own key position
  const device T* relp = rel + rr * prm[2] + hh * prm[3];
  const int rel_d = prm[4];
  queries += hh * prm[0] + rr * prm[1] + simd_lid * qk_per_thread;

  // Each block processes a contiguous chunk of the KV sequence.
  const int chunk = (N + blocks - 1) / blocks;
  const int k_start = block_idx * chunk;
  const int k_end = min(N, k_start + chunk);

  const int kv_batch_head_idx = batch_idx * num_kv_heads + kv_head_idx;
  keys += kv_batch_head_idx * k_head_stride + k_start * k_seq_stride +
      simd_lid * qk_per_thread;
  values += kv_batch_head_idx * v_head_stride + k_start * v_seq_stride +
      simd_lid * v_per_thread;
  out += o_offset * blocks * V + block_idx * V + simd_lid * v_per_thread;
  sums += o_offset * blocks + block_idx;
  maxs += o_offset * blocks + block_idx;

  // Read the query
  {
    thread T qt[qk_per_thread];
    load_vec<T, qk_per_thread>(qt, queries);
    for (int i = 0; i < qk_per_thread; i++) {
      q[i] = static_cast<U>(scale) * static_cast<U>(qt[i]);
    }
  }

  U max_score = Limits<U>::finite_min;
  U sum_exp_score = 0;
  if (block_idx == 0) {
    max_score = static_cast<U>(sinks[rr * prm[5] + hh * prm[6]]);
    sum_exp_score = 1;
  }

  // For each tile of TK keys in this block's chunk
  int i = k_start;
  for (; i + TK <= k_end; i += TK) {
    // Read the keys and compute the scores
    thread T ks[TK][qk_per_thread];
    U scores[TK];
    bool use_key[TK];
    T mb[TK];                                         // ik: the mask's values for this tile
    if (pos - (i + TK - 1) >= R) {                    // whole tile past the relative window: 0
#pragma unroll
      for (int t = 0; t < TK; t++) {
        mb[t] = T(0);
        use_key[t] = true;
      }
    } else {
#pragma unroll
      for (int t = 0; t < TK; t++) {
        const int dist = pos - (i + t);
        mb[t] = relp[clamp(dist, 0, R - 1) * rel_d];
        use_key[t] = dist >= 0;
        if (dist >= R) {
          mb[t] = T(0);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < TK; t++) {
      load_vec<T, qk_per_thread>(ks[t], keys + t * int(k_seq_stride));
    }
#pragma unroll
    for (int t = 0; t < TK; t++) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += q[j] * static_cast<U>(ks[t][j]);
      }
      score = simd_sum(score);

      if (use_key[t]) {
        score += static_cast<U>(mb[t]);
      }
      scores[t] = use_key[t] ? score : Limits<U>::finite_min;
    }

    U tile_max = scores[0];
#pragma unroll
    for (int t = 1; t < TK; t++) {
      tile_max = max(tile_max, scores[t]);
    }
    U new_max = max(max_score, tile_max);

    // Read the values
    thread T vs[TK][v_per_thread];
#pragma unroll
    for (int t = 0; t < TK; t++) {
      load_vec<T, v_per_thread>(vs[t], values + t * int(v_seq_stride));
    }

    // Rescale the accumulators only when the running max actually increased
    if (new_max > max_score) {
      U factor = fast::exp(max_score - new_max);
      sum_exp_score *= factor;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] *= factor;
      }
      max_score = new_max;
    }

    // Update the accumulators
#pragma unroll
    for (int t = 0; t < TK; t++) {
      U p = use_key[t] ? fast::exp(scores[t] - max_score) : U(0);
      sum_exp_score += p;
#pragma unroll
      for (int j = 0; j < v_per_thread; j++) {
        o[j] += p * static_cast<U>(vs[t][j]);
      }
    }

    // Move the pointers to the next tile
    keys += TK * int(k_seq_stride);
    values += TK * int(v_seq_stride);
  }

  // Process the remaining keys of the chunk
  for (; i < k_end; i++) {
    const int dist = pos - i;                         // ik: the mask's value for key i
    bool use_key = dist >= 0;
    if (use_key) {
      // Compute the i-th score
      thread T k[qk_per_thread];
      load_vec<T, qk_per_thread>(k, keys);
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += q[j] * static_cast<U>(k[j]);
      }
      score = simd_sum(score);

      score += dist < R ? static_cast<U>(relp[dist * rel_d]) : U(0);

      // Update the accumulators
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      // Update the output accumulator
      thread T vt[v_per_thread];
      load_vec<T, v_per_thread>(vt, values);
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * static_cast<U>(vt[j]);
      }
    }

    // Move the pointers to the next kv
    keys += int(k_seq_stride);
    values += int(v_seq_stride);
  }

  // Write the sum and max and outputs
  if (simd_lid == 0) {
    sums[0] = sum_exp_score;
    maxs[0] = max_score;
  }

  for (int i = 0; i < v_per_thread; i++) {
    out[i] = o[i];
  }
}

template <typename T, int D>
[[kernel, max_total_threads_per_threadgroup(1024)]] void ik_vfa_2pass_2(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& blocks [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;

  typedef float U;

  thread U o[elem_per_thread] = {0};
  threadgroup U outputs[BN * BD];

  // Adjust positions
  const int head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int q_offset = head_idx * tpg.y + q_seq_idx;
  partials += q_offset * blocks * D + simd_gid * D + simd_lid * elem_per_thread;
  sums += q_offset * blocks;
  maxs += q_offset * blocks;
  out += q_offset * D + simd_gid * elem_per_thread;

  // Set defaults
  U sum_exp_score = 0.0;
  U max_score = Limits<U>::finite_min;

  // Reduce the max
  for (int b = 0; b < blocks / BN; ++b) {
    max_score = max(max_score, maxs[simd_lid + BN * b]);
  }
  max_score = simd_max(max_score);

  // Reduce the d
  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sums[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);

  // Reduce the sum exp and partials
  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs[simd_gid] - max_score);

    // Update the output accumulator
    for (int i = 0; i < elem_per_thread; i++) {
      o[i] += factor * partials[i];
    }
    maxs += BN;
    sums += BN;
    partials += BN * D;
  }

  // Use shared memory to transpose and reduce the final block
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // And write the output
  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) {
      out[i] = static_cast<T>(o[i]);
    }
  }
}
