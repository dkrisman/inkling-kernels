"""E112: what a quantized KV cache would do to Inkling 2's outputs, simulated in the replay harness.

`wrap(cache, mode)` replaces the KVCache of each full-attention layer visit (the only KV that grows with the
context: 8 visits per token) in a prompt cache built by `make_prompt_cache`:

  kv4     keys and values rounded to NVFP4 as they are written (blocks of 16 along the head dimension: E2M1 values
          0, 0.5, 1, 1.5, 2, 3, 4, 6 times a block scale of max/6 kept to an E4M3 mantissa), stored back as bf16.
          The numbers attention reads are the ones an NVFP4 cache would decode; nothing is saved.
  k8v4    keys to 8 bits (signed, block scale max/127), values to NVFP4
  k4, v4  only the keys, or only the values, to NVFP4
  kvt4    keys and values to 4-bit codes with fitted magnitudes (INKLING_KV_TABLE, from kvfit.py), same block scales
  collect no rounding; samples of |x| / block maximum are saved (INKLING_KV_COLLECT) for kvfit.py
  kvi4    keys and values to 4-bit integers with NVFP4's block scales (the grid alone differs from kv4)
  kvf8    keys and values to MXFP8 (E4M3 values, a power-of-two scale per block of 32); kf8v4: MXFP8 keys, NVFP4 values
  kvr4    kv4 behind a rotation: each 128-value vector is multiplied by a fixed sign-flipped Hadamard matrix, rounded
          to NVFP4, and rotated back (what attention would read from a rotated NVFP4 cache)
  ...s    the same with the last full-attention visit left at full precision (oMLX's skip-last rule), e.g. kv4s
  ...+N   the newest N rows stay exact (the packed cache's bf16 tail): a row is rounded when N newer rows exist, so
          a prefill chunk reads itself exactly and the completion reads its last N tokens exactly, e.g. kv4+256
  ...@a,b only these full-attention visits (0-7, in the order the model runs them) are rounded, e.g. kv4@3
  aff8    oMLX's own 8-bit KV cache (Affine8KVCache: rotated signed int8), last visit left at full precision,
          as the server's `turboquant_kv_scheme: affine8` does
  aff4    oMLX's own 4-bit KV cache (Affine4KVCache), the same way; the server does not enable it for Inkling 2

Used by research/distill/recapture.py when INKLING_KV_SIM is set (teacher-forced replay of stored tokens), so a
variant's next-token distributions can be compared with the unquantized replay position by position.
"""
import os

import mlx.core as mx
from mlx_lm.models.cache import KVCache


def _e4m3(s):
    e = mx.floor(mx.log2(s))
    p = mx.power(2.0, e)
    return mx.round(s / p * 8) / 8 * p


def nvfp4(x):
    shp = x.shape
    xf = x.astype(mx.float32).reshape(*shp[:-1], shp[-1] // 16, 16)
    s = _e4m3(mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True), 1e-20) / 6.0)
    y = mx.abs(xf) / s
    q = ((y >= 0.25) * 0.5 + (y >= 0.75) * 0.5 + (y >= 1.25) * 0.5 + (y >= 1.75) * 0.5
         + (y >= 2.5) * 1.0 + (y >= 3.5) * 1.0 + (y >= 5.0) * 2.0)
    return (mx.sign(xf) * q * s).reshape(shp).astype(x.dtype)


def int8(x):
    shp = x.shape
    xf = x.astype(mx.float32).reshape(*shp[:-1], shp[-1] // 16, 16)
    s = mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True), 1e-20) / 127.0
    return (mx.clip(mx.round(xf / s), -127, 127) * s).reshape(shp).astype(x.dtype)


def int4(x):
    """Signed 4-bit integers (-7..7) times a scale per block of 16: NVFP4's layout with a uniform grid."""
    shp = x.shape
    xf = x.astype(mx.float32).reshape(*shp[:-1], shp[-1] // 16, 16)
    s = _e4m3(mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True), 1e-20) / 7.0)
    return (mx.clip(mx.round(xf / s), -7, 7) * s).reshape(shp).astype(x.dtype)


def fp8(x):
    """MXFP8: E4M3 values (3 mantissa bits, 4 exponent bits) under a power-of-two scale per block of 32."""
    shp = x.shape
    xf = x.astype(mx.float32).reshape(*shp[:-1], shp[-1] // 32, 32)
    a = mx.abs(xf)
    top = mx.floor(mx.log2(mx.maximum(mx.max(a, axis=-1, keepdims=True), 1e-30)))   # the block's top binade
    e = mx.maximum(mx.floor(mx.log2(mx.maximum(a, 1e-30))), top - 14)               # 15 normal binades, then subnormal
    step = mx.power(2.0, e - 3)
    return (mx.sign(xf) * mx.round(a / step) * step).reshape(shp).astype(x.dtype)


def table4(levels, clip=1.0):
    """A 4-bit code with any 8 magnitudes (sign + 3 bits), under NVFP4's block scales: `levels` ascending, the top
    one stands for clip x the block's maximum. NVFP4 is levels (0, .5, 1, 1.5, 2, 3, 4, 6), integers (0..7)."""
    lv = mx.array(levels, dtype=mx.float32)
    mids = (lv[1:] + lv[:-1]) / 2
    top = float(levels[-1])

    def q(x):
        shp = x.shape
        xf = x.astype(mx.float32).reshape(*shp[:-1], shp[-1] // 16, 16)
        a = mx.abs(xf)
        s = _e4m3(mx.maximum(mx.max(a, axis=-1, keepdims=True), 1e-20) * clip / top)
        y = a / s
        idx = mx.sum(mx.expand_dims(y, -1) >= mids, axis=-1)
        return (mx.sign(xf) * mx.take(lv, idx) * s).reshape(shp).astype(x.dtype)
    return q


def rotated(q, n=128, seed=0):
    """q applied in a rotated basis: x -> q(x R) R^T with R = diag(signs) x Hadamard / sqrt(n), fixed by `seed`."""
    import numpy as np
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    d = np.random.default_rng(seed).choice([-1.0, 1.0], n)
    R = mx.array((d[:, None] * h / np.sqrt(n)).astype(np.float32))

    def f(x):
        return (q(x.astype(mx.float32) @ R).astype(mx.float32) @ R.T).astype(x.dtype)
    return f


_SAMPLES = {}


def _collector(kind, visit):
    """Record |x| / block maximum of prefill-sized writes (a sample), per key/value and layer visit."""
    import numpy as np

    def q(x):
        if x.shape[2] >= 64:
            xf = x.astype(mx.float32).reshape(*x.shape[:-1], x.shape[-1] // 16, 16)[:, :, ::16]
            a = mx.abs(xf)
            y = a / mx.maximum(mx.max(a, axis=-1, keepdims=True), 1e-20)
            rows = _SAMPLES.setdefault((kind, visit), [])
            if sum(len(r) for r in rows) < 1_500_000:
                rows.append(np.array(y.reshape(-1).astype(mx.float16)))
        return x
    return q


def _save_samples():
    import numpy as np
    path = os.environ.get("INKLING_KV_COLLECT")
    if path and _SAMPLES:
        np.savez(f"{path}.{os.getpid()}.npz", **{f"{k}{v}": np.concatenate(r) for (k, v), r in _SAMPLES.items()})


class SimKV(KVCache):
    kq = vq = None
    tail = 0          # rows kept exact at the end (0: every row is rounded as it is written)
    _rounded = 0      # with a tail: rows [0, _rounded) are rounded

    def update_and_fetch(self, keys, values):
        if not self.tail:
            if self.kq is not None:
                keys = self.kq(keys)
            if self.vq is not None:
                values = self.vq(values)
            return super().update_and_fetch(keys, values)
        self._rounded = min(self._rounded, self.offset)        # after a trim
        p, e = self._rounded, self.offset - self.tail
        if self.keys is not None and e > p:
            if self.kq is not None:
                self.keys[..., p:e, :] = self.kq(self.keys[..., p:e, :])
            if self.vq is not None:
                self.values[..., p:e, :] = self.vq(self.values[..., p:e, :])
            self._rounded = e
        return super().update_and_fetch(keys, values)


MODES = {"kvr4": (rotated(nvfp4), rotated(nvfp4)),
         "kv4": (nvfp4, nvfp4), "k8v4": (int8, nvfp4), "k4": (nvfp4, None), "v4": (None, nvfp4), "kv8": (int8, int8),
         "kvf8": (fp8, fp8), "kf8v4": (fp8, nvfp4), "kvi4": (int4, int4)}


def wrap(cache, mode):
    idx = [i for i, c in enumerate(cache) if type(c) is KVCache]
    mode, _, only = mode.partition("@")
    mode, _, tail = mode.partition("+")
    skip_last = mode.endswith("s") or mode in ("aff8", "aff4")
    base = mode[:-1] if mode.endswith("s") else mode
    todo = idx[:-1] if skip_last else idx
    if only:
        todo = [idx[int(n)] for n in only.split(",")]
    if base in ("aff8", "aff4"):
        from omlx.affine4 import Affine4KVCache, Affine8KVCache
        from omlx.patches.turboquant_attention import apply_turboquant_attention_patch
        apply_turboquant_attention_patch()
        for i in todo:
            cache[i] = Affine8KVCache(bits=8.0) if base == "aff8" else Affine4KVCache(bits=4.0)
        return cache
    if base == "collect":       # no change to the cache's contents: samples for fitting a grid (kvfit.py)
        import atexit
        if not _SAMPLES:
            atexit.register(_save_samples)
        for n, i in enumerate(todo):
            c = SimKV()
            c.kq, c.vq = _collector("k", n), _collector("v", n)
            cache[i] = c
        return cache
    if base == "kvt4":          # fitted grids: INKLING_KV_TABLE=file.json with "k" and "v" level lists and clips
        import json
        t = json.load(open(os.environ["INKLING_KV_TABLE"]))
        kq, vq = table4(t["k"], t.get("k_clip", 1.0)), table4(t["v"], t.get("v_clip", 1.0))
    else:
        kq, vq = MODES[base]
    for i in todo:
        c = SimKV()
        c.kq, c.vq, c.tail = kq, vq, int(tail or 0)
        cache[i] = c
    return cache
