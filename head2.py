"""Two-stage verify LM head (wave beta; opt-in: INKLING_HEAD2=M, e.g. 4096; NOT exact).

The LM head is bandwidth-bound: every verify block reads all 0.49 GB of 8-bit weights. Here a
verify block of 2-4 rows runs

  screen   a 4-bit copy of the head over the whole vocabulary (half the bytes): stock
           quantized_matmul, as draftq.py's head4 does for the drafter;
  K-thr    one threadgroup per row: a histogram of every STRIDE-th screen logit, and from it the
           value above which about M tokens of the row lie;
  K-res    the live head's tile (4 tokens per simdgroup): a token whose screen logit reaches the
           threshold in ANY row gets its exact 8-bit logit in every row; all other tokens keep
           the screen logit, and a simdgroup with no such token returns at once.

The exact logits follow oMLX's row-exact tile (row_exact_qmv.row_exact_tile: MLX's one-row
qmv_fast traversal, same helpers, same statements), so a rescored token carries the bits the
live head gives it. The rest of the row does not: this head is NOT exact. What that does to the
sampled distribution, the A/Bs and the same-seed comparison on live cycles are in section 3.1 of
research/wave-beta/RESEARCH-FABLE.md (its "Handoff" section says how to turn this
on, check it and turn it off). Tests: tests/test_head2.py, tests/test_head2_guard.py.

It engages only where that was measured: verify cycles of one sampled request whose target
filter is exactly top-p (oMLX's _nucleus_verify_eligible, the acceptance kernel's own test) and
that has no logits processors. Greedy requests, other samplers, wide copy blocks (more than 4
rows) and serial decode keep the exact head.

  K-cert   one tiny kernel behind the acceptance kernels (accept.py): it proves, from the
           threshold, the row's normalizer and the top-p cutoff, that no token still on a screen
           logit is kept by top-p. If it cannot (a row so flat that its nucleus reaches past the
           exact set), or the acceptance kernel itself overflowed, the packet is marked not valid
           and oMLX's dense redraw runs on the exact head's logits. So in every cycle whose
           packet is used, each token top-p keeps carries the exact head's logit; what can still
           differ from the exact head is where the top-p line falls, by one group of equal
           logits, because the row's total mass includes the screen's tail.

Log-probabilities returned to a client come from the two-stage rows: for a kept token they
differ from the exact head's by the normalizer's error (at most 1.3e-3 nats in the test rows).

Not installed in production. INKLING_HEAD2 unset or 0: nothing is wrapped. Needs the acceptance
kernels (INKLING_DRAFT=...,accept) for K-cert; without them it does not activate in a server.
"""

from __future__ import annotations

import logging
import os

import mlx.core as mx

from tlmap import TLMap

log = logging.getLogger("inkling_kernels")

TARGET = int(os.environ.get("INKLING_HEAD2", "0") or 0)          # tokens rescored per row (about)
STRIDE = int(os.environ.get("INKLING_HEAD2_STRIDE", "16"))       # K-thr samples every STRIDE-th token
TGS = int(os.environ.get("INKLING_HEAD2_TGS", "256"))            # K-thr threadgroup size
SCREEN_BITS = int(os.environ.get("INKLING_HEAD2_BITS", "4"))
SCREEN_GS = int(os.environ.get("INKLING_HEAD2_GS", "64"))
GEOM = int(os.environ.get("INKLING_HEAD2_G", "4"))               # K-res tokens per simdgroup: 4, 8, 16 or 32
WHEN = os.environ.get("INKLING_HEAD2_WHEN", "cycle")              # cycle: eligible verify cycles only; always: benches
MARGIN = float(os.environ.get("INKLING_HEAD2_MARGIN", "1e-3"))    # K-cert slack in nats (a large value flags every cycle: tests)
# Wide blocks (off by default): INKLING_HEAD2_ROWS=N also routes 5..N-row blocks through the screen.
# The screen runs once over all rows; K-res runs per chunk of at most INKLING_HEAD2_CHUNK rows, so a
# token is rescored in a row when its screen logit reaches the threshold in any row of that row's chunk.
ROWS_MAX = max(4, int(os.environ.get("INKLING_HEAD2_ROWS", "4")))
CHUNK = int(os.environ.get("INKLING_HEAD2_CHUNK", "4"))
ROWS_OK = tuple(range(2, ROWS_MAX + 1))
NBINS = 4096                                                      # histogram bins over [LO, LO + NBINS / SCALE)
STATS = {"two_stage": 0, "stock": 0, "sampler": 0, "redrawn": 0, "overflow": 0, "flagged": 0, "uncertified": 0,
         "redrafted": 0}
_CYCLE_START = {"gen": None, "ok": None, "when": WHEN, "ts": None, "certified": False, "why": None, "pre": None,
                "redraw": None}
_CYCLE = TLMap(lambda: dict(_CYCLE_START))   # per thread: the verify cycle in progress on it

_CONSTS = """
constant constexpr float H2_LO = -64.0f;
constant constexpr float H2_SCALE = 16.0f;
"""

# K-thr -------------------------------------------------------------------------------------
# The key is linear in the logit: 1/16 per bin over [-64, 192) (screen logits measured between
# -41 and 93, thresholds between -3 and 20), which is bfloat16's own grid at 8 to 16. The
# threshold is the lower edge of the bin where the count from the top reaches TARGET samples;
# K-res then takes every token at or above it.
_THR = """
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint PER = NBINS / TGS;
    threadgroup atomic_uint h[NBINS];
    threadgroup uint scan[TGS];
    threadgroup atomic_int found;
    for (uint b = tid; b < NBINS; b += TGS)
        atomic_store_explicit(&h[b], 0u, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&found, -1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device T* x = scr + row * V_SIZE;
    const uint NS = V_SIZE / STRIDE;
    for (uint j = tid; j < NS; j += TGS) {
        float v = float(x[j * STRIDE]);
        int b = clamp(int((v - H2_LO) * H2_SCALE), 0, int(NBINS) - 1);
        atomic_fetch_add_explicit(&h[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint own[PER];
    uint s = 0;
    for (uint j = 0; j < PER; ++j) {
        own[j] = atomic_load_explicit(&h[tid * PER + j], memory_order_relaxed);
        s += own[j];
    }
    scan[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {   // samples above each thread's bins: serial, fixed order
        uint acc = 0;
        for (int t = int(TGS) - 1; t >= 0; --t) { uint v = scan[t]; scan[t] = acc; acc += v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above = scan[tid];
    for (int j = int(PER) - 1; j >= 0; --j) {
        uint c = own[j];
        if (above < uint(TARGET) && above + c >= uint(TARGET))
            atomic_store_explicit(&found, int(tid * PER) + j, memory_order_relaxed);
        above += c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int b = atomic_load_explicit(&found, memory_order_relaxed);
        // fewer than TARGET samples in all (cannot happen for a vocabulary): rescore everything
        thr[row] = b < 0 ? -INFINITY : (H2_LO + float(b) / H2_SCALE);
    }
"""

# K-res -------------------------------------------------------------------------------------
# Per rescored column this is row_exact_tile's arithmetic for one output column and ROWS rows
# (qmv_fast: every lane walks its VALUES_PER_THREAD of each K block, the 32 lanes meet in one
# simd_sum). The hit mask is shared with simd_or, so the 32 lanes take every branch together.
_RES_FN = """
// The thresholds (ROWS floats) arrive in the constant address space, so their pointer type is
// a template parameter, as in row_exact_tile.
// A simdgroup owns RPS = 4 consecutive tokens, a threadgroup two simdgroups: the live head's
// tile (row_exact_tile), so no simdgroup walks more than one pass of K blocks. (A first version
// gave a simdgroup 32 tokens and rescored its hits one after another: 140 us whatever M was,
// the serial chain of a chunk where every token hits.)
template <typename T, int K_SIZE, int V_SIZE, int ROWS, typename TP>
METAL_FUNC void head2_rescore(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* scr,
    TP thr,
    device T* y,
    int tile,
    uint simd_gid,
    uint simd_lid) {
  constexpr int RPS = RESULTS_PER_SIMDGROUP;
  const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
  const int in_vec_size_g = K_SIZE / GS;
  const int col0 = tile * (2 * RPS) + int(simd_gid) * RPS;
  // lane r < RPS owns column col0 + r: it passes the screen logits through and reports a hit
  uint hit = 0;
  if (simd_lid < uint(RPS)) {
    const int col = col0 + int(simd_lid);
    for (int i = 0; i < ROWS; i++) {
      T v = scr[i * V_SIZE + col];
      y[i * V_SIZE + col] = v;
      hit |= (float(v) >= thr[i]) ? (1u << simd_lid) : 0u;
    }
  }
  const uint mask = simd_or(hit);
  if (mask == 0u) {
    return;
  }

  const device uint8_t* ws = (const device uint8_t*)w + col0 * in_vec_size_w +
      int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const device T* sc = scales + col0 * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* bs = biases + col0 * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* xp = x + int(simd_lid) * VALUES_PER_THREAD;

  float result[ROWS][RPS];
  for (int i = 0; i < ROWS; i++) {
    for (int r = 0; r < RPS; r++) {
      result[i][r] = 0;
    }
  }
  for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
    float xs[ROWS][VALUES_PER_THREAD];
    float sums[ROWS];
    for (int i = 0; i < ROWS; i++) {
      sums[i] = load_vector<T>(xp + i * K_SIZE, xs[i]);
    }
    for (int r = 0; r < RPS; r++) {
      if (((mask >> r) & 1u) == 0u) {
        continue;
      }
      float wq[W_TERMS];
      decode_w(ws + r * in_vec_size_w, wq);
      float s = sc[r * in_vec_size_g];
      float b = bs[r * in_vec_size_g];
      for (int i = 0; i < ROWS; i++) {
        result[i][r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
    }
    ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sc += BLOCK_SIZE / GS;
    bs += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }
  for (int i = 0; i < ROWS; i++) {
    for (int r = 0; r < RPS; r++) {
      if (((mask >> r) & 1u) == 0u) {
        continue;
      }
      float v = simd_sum(result[i][r]);
      if (simd_lid == uint(r)) {
        y[i * V_SIZE + col0 + r] = static_cast<T>(v);
      }
    }
  }
}
"""

_RES = """
    head2_rescore<T, K_SIZE, V_SIZE, ROWS>(
        x, w, scales, biases, scr, thr, y,
        int(threadgroup_position_in_grid.z),
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""

# The same with G = 8, 16 or 32 tokens per simdgroup (INKLING_HEAD2_G): fewer threads to launch
# for the tokens that do not hit, and a simdgroup with more than RPS hits takes them RPS columns
# per pass. Each column's arithmetic is unchanged, so the output is the same bit for bit.
_RES_FN_G = """
template <typename T, int K_SIZE, int V_SIZE, int ROWS, int G, typename TP>
METAL_FUNC void head2_rescore_g(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* scr,
    TP thr,
    device T* y,
    int chunk,
    uint simd_lid) {
  constexpr int RPS = RESULTS_PER_SIMDGROUP;
  const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
  const int in_vec_size_g = K_SIZE / GS;
  const int col0 = chunk * G;
  uint hit = 0;
  if (simd_lid < uint(G)) {
    const int col = col0 + int(simd_lid);
    for (int i = 0; i < ROWS; i++) {
      T v = scr[i * V_SIZE + col];
      y[i * V_SIZE + col] = v;
      hit |= (float(v) >= thr[i]) ? (1u << simd_lid) : 0u;
    }
  }
  uint mask = simd_or(hit);
  const device uint8_t* w0 = (const device uint8_t*)w + col0 * in_vec_size_w +
      int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const device T* sc0 = scales + col0 * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* bs0 = biases + col0 * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  while (mask != 0u) {
    int cols[RPS];
    int n = 0;
    for (int r = 0; r < RPS; r++) {
      cols[r] = 0;
      if (mask != 0u) {
        cols[r] = int(ctz(mask));
        mask &= mask - 1u;
        n = r + 1;
      }
    }
    const device uint8_t* ws = w0;
    const device T* sc = sc0;
    const device T* bs = bs0;
    const device T* xp = x + int(simd_lid) * VALUES_PER_THREAD;
    float result[ROWS][RPS];
    for (int i = 0; i < ROWS; i++) {
      for (int r = 0; r < RPS; r++) {
        result[i][r] = 0;
      }
    }
    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
      float xs[ROWS][VALUES_PER_THREAD];
      float sums[ROWS];
      for (int i = 0; i < ROWS; i++) {
        sums[i] = load_vector<T>(xp + i * K_SIZE, xs[i]);
      }
      for (int r = 0; r < n; r++) {
        float wq[W_TERMS];
        decode_w(ws + cols[r] * in_vec_size_w, wq);
        float s = sc[cols[r] * in_vec_size_g];
        float b = bs[cols[r] * in_vec_size_g];
        for (int i = 0; i < ROWS; i++) {
          result[i][r] += s * wdot(wq, xs[i]) + sums[i] * b;
        }
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    for (int r = 0; r < n; r++) {
      for (int i = 0; i < ROWS; i++) {
        float v = simd_sum(result[i][r]);
        if (int(simd_lid) == cols[r]) {
          y[i * V_SIZE + col0 + cols[r]] = static_cast<T>(v);
        }
      }
    }
  }
}
"""

_RES_G = """
    head2_rescore_g<T, K_SIZE, V_SIZE, ROWS, G>(
        x, w, scales, biases, scr, thr, y,
        int(threadgroup_position_in_grid.z) * 2 + int(simdgroup_index_in_threadgroup),
        thread_index_in_simdgroup);
"""

# K-cert ------------------------------------------------------------------------------------
# One thread per packet element. A token that kept its screen logit has a screen logit below its
# row's threshold (K-res rescored every token at or above it), so its log-probability is below
# edge = softcap(threshold) - logsumexp(row). If edge is below the acceptance kernel's cutoff
# (the lowest log-probability top-p keeps), no such token is kept in that row. Otherwise the
# packet's validity flag is cleared, as the acceptance kernel clears it on an overflow, and the
# cycle is redrawn from the exact head's logits. The verdict reads logits only, never a draw, so
# the redraw keeps the distribution (the argument of oMLX's _settled_verify).
_CERT = """
    const uint i = thread_position_in_grid.x;
    int v = packet[i];
    if (i == uint(N) - 1u) {
        bool cert = true;
        for (int r = 0; r < ROWS; r++) {
            const float lse = z[r * V_SIZE] - lp[r * V_SIZE];      // token 0 is never banned
            const float edge = tanh(thr[r] / H2_CAP) * H2_CAP - lse;
            cert = cert && (edge + H2_MARGIN < cuts[r]);
        }
        // bit 0: the acceptance kernel's own flag; bit 1: this certificate
        why[0] = (v != 0 ? 1 : 0) | (cert ? 2 : 0);
        v = (v != 0 && cert) ? 1 : 0;
    }
    out[i] = v;
"""

_K = {}


def _cert_kernel(cap: float, margin: float):
    key = ("cert", cap, margin)
    if key not in _K:
        _K[key] = mx.fast.metal_kernel(
            name="inkling_head2_cert", input_names=["packet", "cuts", "thr", "z", "lp"],
            output_names=["out", "why"],
            header=f"constant constexpr float H2_CAP = {cap!r}f;\nconstant constexpr float H2_MARGIN = {margin!r}f;\n",
            source=_CERT)
    return _K[key]


def certify(packet, cuts, thr, z, lp, cap: float, margin: float | None = None):
    """The acceptance packet with its validity flag cleared unless every row passes K-cert, and
    why [1]: bit 0 the acceptance kernel's own flag, bit 1 the certificate.

    packet [2k + 3] from accept.verify_packet, cuts [rows] its top-p cutoffs, thr [rows] K-thr's
    thresholds, z [.., rows, V] the two-stage logits after the logit tail, lp [rows, V] the
    normalized rows the packet was drawn from, cap the model's logit softcap."""
    rows, v, n = int(lp.shape[0]), int(lp.shape[1]), int(packet.shape[0])
    out, why = _cert_kernel(float(cap), MARGIN if margin is None else float(margin))(
        inputs=[packet, cuts, thr, z, lp.astype(mx.float32)],
        template=[("ROWS", rows), ("V_SIZE", v), ("N", n)],
        grid=(n, 1, 1), threadgroup=(n, 1, 1),
        output_shapes=[(n,), (1,)], output_dtypes=[packet.dtype, mx.int32])
    return out, why


def _thr_kernel():
    if "thr" not in _K:
        _K["thr"] = mx.fast.metal_kernel(
            name="inkling_head2_thr", input_names=["scr"], output_names=["thr"],
            header=_CONSTS, source=_THR)
    return _K["thr"]


def _res_kernel(bits: int, group_size: int, wide: bool = False):
    key = ("res", bits, group_size, wide)
    if key not in _K:
        from omlx.patches import row_exact_qmv as R
        _K[key] = mx.fast.metal_kernel(
            name=f"inkling_head2_res{'g' if wide else ''}_b{bits}_gs{group_size}",
            input_names=["x", "w", "scales", "biases", "scr", "thr"], output_names=["y"],
            header=R._header(bits, group_size, True) + (_RES_FN_G if wide else _RES_FN),
            source=_RES_G if wide else _RES)
    return _K[key]


def supported(head, h) -> bool:
    """The exact head must be the layout K-res transcribes: affine, a bit width whose one-row call
    is qmv_fast at this width, bfloat16 rows, a vocabulary that is a multiple of 32."""
    import mlx.nn as nn
    from omlx.patches.moe_verify_gather import qmv_fast_layout
    if type(head) is not nn.QuantizedLinear or getattr(head, "mode", "affine") != "affine":
        return False
    v, k = int(head.weight.shape[0]), int(head.scales.shape[-1]) * int(head.group_size)
    return (head.get("biases") is not None and "bias" not in head and h.dtype == mx.bfloat16
            and head.scales.dtype == h.dtype and h.shape[-1] == k and v % 8 == 0
            and qmv_fast_layout(k, v, int(head.bits)))


def screen_weights(model):
    """The 4-bit copy of the head. draftq.py's head4 builds the same copy for the drafter and
    leaves it on the head module; without it one is built here, once per head."""
    head = model.lm_head
    shared = head.__dict__.get("_ik_head4")
    if shared is not None and tuple(shared[3:5]) == (SCREEN_GS, SCREEN_BITS):
        if not _K.get("said"):
            _K["said"] = True
            log.warning("inkling-kernels: head2 screens with the drafter's 4-bit head copy (no extra memory)")
        return shared[:3]
    w4 = head.__dict__.get("_ik_head2_screen")
    if w4 is None:
        w = mx.dequantize(head.weight, head.scales, head.get("biases"), head.group_size, head.bits)
        w4 = mx.quantize(w.astype(mx.bfloat16), group_size=SCREEN_GS, bits=SCREEN_BITS)
        mx.eval(*w4)
        del w
        object.__setattr__(head, "_ik_head2_screen", w4)
        log.warning("inkling-kernels: head2 built its own %d-bit head copy (+%.2f GB)", SCREEN_BITS,
                    sum(a.nbytes for a in w4) / 2 ** 30)
    return w4


def screen(model, flat):
    w4, s4, b4 = screen_weights(model)
    return mx.quantized_matmul(flat, w4, s4, b4, transpose=True, group_size=SCREEN_GS, bits=SCREEN_BITS)


def threshold(scr, target: int):
    rows, v = scr.shape
    return _thr_kernel()(
        inputs=[scr],
        template=[("T", scr.dtype), ("V_SIZE", v), ("STRIDE", STRIDE), ("TARGET", max(1, target // STRIDE)),
                  ("NBINS", NBINS), ("TGS", TGS)],
        grid=(TGS * rows, 1, 1), threadgroup=(TGS, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.float32])[0]


def rescore(head, flat, scr, thr, geom: int | None = None):
    rows, k = flat.shape
    v = int(head.weight.shape[0])
    g = GEOM if geom is None else geom
    if g == 4 or v % (2 * g):
        return _res_kernel(int(head.bits), int(head.group_size))(
            inputs=[flat, head.weight, head.scales, head.biases, scr, thr],
            template=[("T", flat.dtype), ("K_SIZE", k), ("V_SIZE", v), ("ROWS", rows)],
            grid=(32, 2, v // 8), threadgroup=(32, 2, 1),
            output_shapes=[(rows, v)], output_dtypes=[flat.dtype])[0]
    return _res_kernel(int(head.bits), int(head.group_size), True)(
        inputs=[flat, head.weight, head.scales, head.biases, scr, thr],
        template=[("T", flat.dtype), ("K_SIZE", k), ("V_SIZE", v), ("ROWS", rows), ("G", g)],
        grid=(32, 2, v // (2 * g)), threadgroup=(32, 2, 1),
        output_shapes=[(rows, v)], output_dtypes=[flat.dtype])[0]


def chunks(rows: int, size: int | None = None) -> list[tuple[int, int]]:
    """K-res row chunks (start, count): as few as hold at most `size` rows each, sizes as equal as possible."""
    size = CHUNK if size is None else size
    n = -(-rows // size)
    base, extra = divmod(rows, n)
    out, start = [], 0
    for i in range(n):
        c = base + (i < extra)
        out.append((start, c))
        start += c
    return out


def two_stage(model, h, target: int | None = None, parts: bool = False, chunk: int | None = None, segs=None):
    """The head's output for verify rows h [..., rows, K]: exact for about `target` tokens per row.
    segs: K-res row chunks (start, count) to use instead of chunks() (a shared forward: one per request)."""
    rows, k = int(h.shape[-2]), int(h.shape[-1])
    flat = h.reshape(rows, k)
    scr = screen(model, flat)
    thr = threshold(scr, TARGET if target is None else target)
    parts_ = list(segs) if segs is not None else chunks(rows, chunk)
    if len(parts_) == 1:
        y = rescore(model.lm_head, flat, scr, thr)
    else:
        y = mx.concatenate([rescore(model.lm_head, flat[a:a + c], scr[a:a + c], thr[a:a + c]) for a, c in parts_],
                           axis=0)
    out = y.reshape(*h.shape[:-1], y.shape[-1])
    return (out, scr, thr) if parts else out


def _eligible(bg, gen_batch, vocab: int) -> bool:
    """Where this head was measured: one request, sampled, top-p only (no top-k, min-p or XTC),
    no logits processors. Greedy and every other request keep the exact head."""
    try:
        if len(getattr(gen_batch, "uids", ())) != 1 or bg._proc_list(gen_batch) is not None:
            return False
        return bool(bg._nucleus_verify_eligible(bg._resolve_sampler(gen_batch), vocab))
    except Exception:  # noqa: BLE001
        return False


def activate(when: str | None = None) -> bool:
    """Route 2-4 row verify blocks through the two-stage head (class-level, once).

    when="cycle" (the default, INKLING_HEAD2_WHEN): only inside a verify cycle of the MTP chain
    whose request passes _eligible, with K-cert behind the acceptance kernels and the exact head
    behind every redraw. when="always": every 2-4 row head call, no certificate (benches and
    tests, which have no generator and draw nothing)."""
    from omlx.patches.inkling2 import model as M
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    if TARGET <= 0 or getattr(M.Model.logits_from_hidden, "_ik_head2", False):
        return False
    _CYCLE["when"] = _CYCLE_START["when"] = when or WHEN
    serving = _CYCLE["when"] != "always"
    A = None
    if serving:
        if "accept" not in os.environ.get("INKLING_DRAFT", "").split(","):
            log.warning("inkling-kernels: two-stage LM head NOT active: it needs the acceptance kernels "
                        "(INKLING_DRAFT=...,accept) for its certificate")
            return False
        import accept as A
    orig = M.Model.logits_from_hidden
    verdicts = {}

    def logits_from_hidden(self, h):
        rows = h.shape[-2] if h.ndim >= 2 else 0
        ok = rows in ROWS_OK and (h.ndim == 2 or all(size == 1 for size in h.shape[:-2]))
        if ok:
            key = (id(self.lm_head), h.dtype, h.shape[-1])
            ok = verdicts.get(key)
            if ok is None:
                ok = verdicts[key] = supported(self.lm_head, h) and float(self._softcap or 0.0) > 0.0
        if ok and serving:
            gen = _CYCLE["gen"]
            if gen is None:
                ok = False
            else:
                if _CYCLE["ok"] is None:                  # once per verify cycle
                    _CYCLE["ok"] = _eligible(bg, gen, int(self.lm_head.weight.shape[0]))
                ok = _CYCLE["ok"]
                if not ok:
                    STATS["sampler"] += 1
        if not ok:
            STATS["stock"] += 1
            return orig(self, h)
        STATS["two_stage"] += 1
        STATS[rows] = STATS.get(rows, 0) + 1
        y, _, thr = two_stage(self, h, parts=True)
        z = M._logit_tail_compiled(y, self._softcap, self._vocab_bias)
        if serving:
            # The exact head's logits for the same rows stay lazy: they are evaluated only if the
            # cycle is redrawn. Built here, inside the armed verify call, so they are the live head's.
            _CYCLE["ts"] = (z, thr, orig(self, h), float(self._softcap))
        return z

    logits_from_hidden._ik_head2 = True
    M.Model.logits_from_hidden = logits_from_hidden
    if serving:
        # K-cert behind the acceptance kernels: accept.verify calls this module global
        orig_vp = A.verify_packet

        def verify_packet(lp, drafts, qids, qlogq, top_p, temp, debug=False):
            ts = _CYCLE["ts"]
            if ts is None or _CYCLE["certified"]:
                return orig_vp(lp, drafts, qids, qlogq, top_p, temp, debug)
            z, thr, _, cap = ts
            packet, cuts, oks, kept, cnt = orig_vp(lp, drafts, qids, qlogq, top_p, temp, True)
            if int(z.shape[-2]) == int(lp.shape[0]):      # the rows this packet was drawn from
                packet, _CYCLE["why"] = certify(packet, cuts, thr, z, lp, cap)
                _CYCLE["certified"] = True
            return (packet, cuts, oks, kept, cnt) if debug else packet

        A.verify_packet = verify_packet

        # A packet that is not valid is redrawn densely by oMLX: from the exact head's logits
        orig_settle = bg._settled_verify

        def settled(host, sampler, combined_lp, drafts, draft_accept_lps):
            ts = _CYCLE["ts"]
            if ts is None:
                # stock-head cycles: an acceptance-kernel overflow is redrawn by oMLX too, and the
                # queued next block is just as stale; record the commit for adopt_predraft
                out = orig_settle(host, sampler, combined_lp, drafts, draft_accept_lps)
                if not host[-1] and _CYCLE["pre"] is not None:
                    STATS["overflow"] += 1
                    k = (len(out) - 2) // 2
                    m = int(out[0])
                    emit = int(out[1 + k + m] if m < k else out[1 + 2 * k])
                    _CYCLE["redraw"] = (*_CYCLE["pre"], [int(d) for d in out[1:1 + m]] + [emit])
                return out
            if not _CYCLE["certified"]:                   # the packet did not pass K-cert: do not use it
                host = [*host[:-1], 0]
                STATS["uncertified"] += 1
            elif not host[-1]:
                STATS["flagged" if int(_CYCLE["why"].item()) & 1 else "overflow"] += 1
            redrawn = not host[-1]
            if redrawn:
                STATS["redrawn"] += 1
                rows = ts[2].reshape(-1, ts[2].shape[-1])
                pad = int(combined_lp.shape[0]) - int(rows.shape[0])
                if pad > 0:                               # a narrowed block is presented K + 1 rows wide
                    rows = mx.concatenate([rows, mx.repeat(rows[-1:], pad, axis=0)], axis=0)
                combined_lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
            out = orig_settle(host, sampler, combined_lp, drafts, draft_accept_lps)
            if redrawn and _CYCLE["pre"] is not None:
                # what the redraw committed: the accepted drafts and the token after them
                k = (len(out) - 2) // 2
                m = int(out[0])
                emit = int(out[1 + k + m] if m < k else out[1 + 2 * k])
                _CYCLE["redraw"] = (*_CYCLE["pre"], [int(d) for d in out[1:1 + m]] + [emit])
            return out

        bg._settled_verify = settled

        # The next block was queued behind the packet before the host read it (bg._predraft), so
        # after a redraw it was drafted from a count and a token that were not committed. oMLX
        # would adopt it all the same (its own paths never redraw while predrafting). Drop it and
        # draft from what was committed, as the cycle does when a clamp changes the count.
        from omlx.speculative.dflash import drafter as DR

        orig_pre = bg._predraft

        def predraft(gen_batch, state, drafter, captured, host_arr, m_arr, anchor):
            _CYCLE["pre"] = (gen_batch, captured)
            return orig_pre(gen_batch, state, drafter, captured, host_arr, m_arr, anchor)

        bg._predraft = predraft
        orig_adopt = DR.DFlashDrafter.adopt_predraft

        def adopt_predraft(self, state, count):
            rd = _CYCLE["redraw"]
            if rd is None or len(rd[2]) != int(count):
                return orig_adopt(self, state, count)
            gen_batch, captured, committed = rd
            self.discard_predraft()
            self.draft([(gen_batch, state, [c[:, :len(committed)] for c in captured],
                         mx.array(committed, dtype=mx.uint32), None)])
            STATS["redrafted"] += 1

        DR.DFlashDrafter.adopt_predraft = adopt_predraft

        orig_cycle = bg._run_verify_cycle_chain

        def cycle(gen_batch, state, **kw):
            _CYCLE.update(gen=gen_batch, ok=None, ts=None, certified=False, why=None, pre=None, redraw=None)
            try:
                return orig_cycle(gen_batch, state, **kw)
            finally:
                _CYCLE.update(gen=None, ts=None, why=None, pre=None, redraw=None)

        bg._run_verify_cycle_chain = cycle

        orig_log = getattr(bg, "_log_mtp_stats", None)
        if orig_log is not None:                          # one line per request, next to oMLX's MTP line
            last = dict(STATS)
            keys = ("two_stage", 2, 3, 4, "stock", "sampler", "redrawn", "overflow", "flagged", "uncertified",
                    "redrafted")

            def log_stats(*a, **k):
                d = {key: STATS.get(key, 0) - last.get(key, 0) for key in keys}
                last.update(STATS)
                log.warning("inkling-kernels: head2 request: two-stage on %d blocks (2/3/4 rows: %d/%d/%d), exact head "
                            "on %d calls (%d of them for the sampler or logits processors); redrawn from the exact "
                            "head %d (acceptance overflow %d, nucleus past the exact set %d, no certificate %d), "
                            "next block drafted again %d",
                            d["two_stage"], d[2], d[3], d[4], d["stock"], d["sampler"], d["redrawn"], d["overflow"],
                            d["flagged"], d["uncertified"], d["redrafted"])
                return orig_log(*a, **k)

            bg._log_mtp_stats = log_stats
    log.warning("inkling-kernels: two-stage LM head on 2-%d row verify blocks (about %d exact tokens per row, "
                "%d-bit screen, %s)", ROWS_MAX, TARGET, SCREEN_BITS,
                "sampled top-p-only requests, certified" if serving else "every block, no certificate")
    return True


def install(model) -> int:
    """decode_bench / chaincost entry (--kernels ...,head2): build the screen and wrap the head for
    every 2-4 row block (a bench has no generator to ask about the sampler)."""
    if TARGET <= 0:
        return 0
    screen_weights(model)
    return int(activate("always"))


def install_text_model(text_model) -> int:
    """Server hook entry: the head lives on the owning Model, so the wrap is class-level."""
    return int(activate())
