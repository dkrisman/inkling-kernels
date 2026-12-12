"""Packed KV cache for Inkling 2's full-attention visits (NOTES.md, "the packed KV cache"; switches off).

Codecs (formats defined in kvcore_ref.py, which these Metal kernels match bit for bit):
  nvfp4   4-bit table code with NVFP4's grid, 74 bytes per 128-value vector
  fit4    the same layout with the grid fitted to the model's keys and values
  fp8     MXFP8, 132 bytes
  i8      block-scaled 8-bit integers, 136 bytes
  bf16    no packing (a key or value side left dense in a mixed profile), 256 bytes

`PackedKV` is a KVCache with two states. Dense (the context is under `pack_min` rows): it *is* mlx-lm's KVCache,
every path and bit unchanged. Packed: rows [0, P) are held as records, the newest rows (at least `tail`, at most
`tail + block` plus the rows of the current call) stay exact in a bf16 tail and are encoded in blocks. The default
tail is the model's relative-bias extent (1,024 rows): the bias band then never reaches a packed row.

M1 has no attention kernel over records. Attention reads bf16: with `mirror=True` (default) the cache also keeps
the decoded history in the KVCache buffer in front of the tail, so `update_and_fetch` returns what a dense cache
returns and any attention path works on it (correct, no memory saved); with `mirror=False` only records and tail
are held and `update_and_fetch` decodes the whole history on every call (the storage M2's kernel will read).

  INKLING_KV_FORMAT=nvfp4|fit4|balanced|balanced-i8|fp8|i8|K:V   (K, V codec names; read by the harness, not by a server)
  INKLING_KV_PACK_MIN=32768   INKLING_KV_TAIL=1024
"""
from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

import kvcore_ref as ref

D = 128
_HEADER = """
inline float ik_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline uint ik_m3(uint m) { return (m + ((1u << 19) - 1u) + ((m >> 20) & 1u)) >> 20; }
inline uint ik_e4m3_enc(float u) {
    uint b = as_type<uint>(u);
    int e = int((b >> 23) & 0xffu) - 127;
    if (e < -6) { float k = rint(u * 512.0f); return k >= 8.0f ? 8u : uint(k); }
    uint m3 = ik_m3(b & 0x7fffffu);
    if (m3 == 8u) { m3 = 0u; e += 1; }
    if (e > 8 || (e == 8 && m3 == 7u)) return 0x7Eu;
    return (uint(e + 7) << 3) | m3;
}
inline float ik_e4m3_dec(uint c) {
    uint e = (c >> 3) & 15u, m = c & 7u;
    return e == 0u ? float(m) * 0.001953125f : float(8u + m) * ik_pow2(int(e) - 10);
}
"""
_ROW = """
    uint gid = thread_position_in_grid.x;
    uint N = uint(x_shape[2]), H = uint(x_shape[1]);
    uint r = gid % N, bh = gid / N, h = bh % H, b = bh / H;
    const device auto* xr = x + b * x_strides[0] + h * x_strides[1] + r * x_strides[2];
    size_t xs = x_strides[3];
"""
_T4_ENC = _ROW + """
    device uint8_t* o = out + size_t(gid) * 74;
    float ct = tab[15];
    float bm[8];
    float vm = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        float m_ = 0.0f;
        for (uint i = 0; i < 16; ++i) m_ = max(m_, abs(float(xr[(k * 16 + i) * xs])));
        bm[k] = m_;
        vm = max(vm, m_);
    }
    float t = vm * ct;
    bool live = t >= 7.888609052210118e-31f;
    int ev = live ? clamp(int((as_type<uint>(t) >> 23) & 0xffu) - 134, -100, 100) : 0;
    float down = ik_pow2(-ev), up = ik_pow2(ev);
    for (uint k = 0; k < 8; ++k) {
        float u = bm[k] * ct;
        uint sb = live ? ik_e4m3_enc(u * down) : 0u;
        float s = ik_e4m3_dec(sb) * up;
        float th[7];
        for (uint j = 0; j < 7; ++j) th[j] = tab[8 + j] * s;
        for (uint i = 0; i < 16; i += 2) {
            uint nb[2];
            for (uint z = 0; z < 2; ++z) {
                float xv = float(xr[(k * 16 + i + z) * xs]);
                float a = abs(xv);
                uint idx = 0u;
                if (s > 0.0f) for (uint j = 0; j < 7; ++j) idx += a >= th[j] ? 1u : 0u;
                nb[z] = idx | (xv < 0.0f ? 8u : 0u);
            }
            o[k * 8 + i / 2] = uint8_t(nb[0] | (nb[1] << 4));
        }
        o[64 + k] = uint8_t(sb);
    }
    o[72] = uint8_t(uint(ev) & 0xffu);
    o[73] = uint8_t(0);
"""
_REC = """
    uint gid = thread_position_in_grid.x;
    uint d = gid % 128u, vec = gid / 128u;
    uint N = uint(c_shape[2]), H = uint(c_shape[1]);
    uint r = vec % N, bh = vec / N, h = bh % H, b = bh / H;
    const device uint8_t* cr = c + b * c_strides[0] + h * c_strides[1] + r * c_strides[2];
"""
_T4_DEC = _REC + """
    uint nib = (uint(cr[d >> 1]) >> ((d & 1u) * 4u)) & 15u;
    int ev = int(cr[72]);
    if (ev > 127) ev -= 256;
    float s = ik_e4m3_dec(uint(cr[64 + (d >> 4)])) * ik_pow2(ev);
    float val = tab[nib & 7u] * s;
    out[gid] = static_cast<OUT_T>((nib & 8u) != 0u ? -val : val);
"""
_FP8_ENC = _ROW + """
    device uint8_t* o = out + size_t(gid) * 132;
    for (uint k = 0; k < 4; ++k) {
        float m_ = 0.0f;
        for (uint i = 0; i < 32; ++i) m_ = max(m_, abs(float(xr[(k * 32 + i) * xs])));
        bool live = m_ >= 7.888609052210118e-31f;
        int X = 0;
        if (live) {
            uint b_ = as_type<uint>(m_);
            X = clamp(int((b_ >> 23) & 0xffu) - 127 - 8 + (ik_m3(b_ & 0x7fffffu) >= 7u ? 1 : 0), -126, 126);
        }
        float down = ik_pow2(-X);
        for (uint i = 0; i < 32; ++i) {
            float xv = float(xr[(k * 32 + i) * xs]);
            float a = abs(xv);
            uint code = (live && a >= 7.888609052210118e-31f) ? ik_e4m3_enc(a * down) : 0u;
            if (xv < 0.0f && code != 0u) code |= 0x80u;
            o[k * 32 + i] = uint8_t(code);
        }
        o[128 + k] = uint8_t(X + 127);
    }
"""
_FP8_DEC = _REC + """
    uint code = uint(cr[d]);
    float val = ik_e4m3_dec(code & 0x7fu) * ik_pow2(int(cr[128 + (d >> 5)]) - 127);
    out[gid] = static_cast<OUT_T>((code & 0x80u) != 0u ? -val : val);
"""
_I8_ENC = _ROW + """
    device uint8_t* o = out + size_t(gid) * 136;
    float c127 = tab[0];
    for (uint k = 0; k < 4; ++k) {
        float m_ = 0.0f;
        for (uint i = 0; i < 32; ++i) m_ = max(m_, abs(float(xr[(k * 32 + i) * xs])));
        float t = m_ * c127;
        float s = clamp(as_type<float>((as_type<uint>(t) + 0x1FFFu) & 0xFFFFE000u), 6.103515625e-05f, 65504.0f);
        for (uint i = 0; i < 32; ++i) {
            float xv = float(xr[(k * 32 + i) * xs]);
            float a = abs(xv), two = a + a;
            int q = clamp(int(floor(a / s + 0.5f)), 0, 127);
            for (uint it = 0; it < 2; ++it) if (float(2 * q + 1) * s <= two) q += 1;
            for (uint it = 0; it < 2; ++it) if (q > 0 && float(2 * q - 1) * s > two) q -= 1;
            if (q > 0 && (q & 1) == 1 && float(2 * q - 1) * s == two) q -= 1;
            q = min(q, 127);
            o[k * 32 + i] = uint8_t(uint(xv < 0.0f ? -q : q) & 0xffu);
        }
        uint hb = as_type<uint>(s);
        uint h16 = ((((hb >> 23) & 0xffu) - 112u) << 10) | ((hb & 0x7fffffu) >> 13);
        o[128 + 2 * k] = uint8_t(h16 & 0xffu);
        o[129 + 2 * k] = uint8_t(h16 >> 8);
    }
"""
_I8_DEC = _REC + """
    int q = int(cr[d]);
    if (q > 127) q -= 256;
    uint k = d >> 5;
    uint h16 = uint(cr[128 + 2 * k]) | (uint(cr[129 + 2 * k]) << 8);
    float s = float(1024u + (h16 & 1023u)) * ik_pow2(int(h16 >> 10) - 25);
    out[gid] = static_cast<OUT_T>(float(q) * s);
"""
_K = {}


def _kernel(name, inputs, source):
    if name not in _K:
        _K[name] = mx.fast.metal_kernel(name="ik_kv_" + name, input_names=inputs, output_names=["out"], source=source,
                                        header=_HEADER, ensure_row_contiguous=False)
    return _K[name]


class Codec:
    """One packed format: encode(x [B, H, n, 128] bf16) -> records [B, H, n, nbytes] uint8; decode is the inverse map."""
    name = ""
    nbytes = 0
    _enc = _dec = _src = None

    def _tabs(self, enc):       # constant inputs of the encode / decode kernel
        return []

    def encode(self, x):
        b, h, n, d = x.shape
        assert d == D, x.shape
        if n == 0:
            return mx.zeros((b, h, 0, self.nbytes), dtype=mx.uint8)
        tabs = self._tabs(True)
        k = _kernel(self._src + "_enc", ["x"] + ["tab"] * len(tabs), self._enc)
        return k(inputs=[x] + tabs, grid=(b * h * n, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[(b, h, n, self.nbytes)], output_dtypes=[mx.uint8])[0]

    def decode(self, c, dtype=mx.bfloat16):
        b, h, n, nb = c.shape
        assert nb == self.nbytes and c.dtype == mx.uint8, (c.shape, c.dtype)
        if n == 0:
            return mx.zeros((b, h, 0, D), dtype=dtype)
        tabs = self._tabs(False)
        k = _kernel(self._src + "_dec", ["c"] + ["tab"] * len(tabs), self._dec)
        return k(inputs=[c] + tabs, template=[("OUT_T", dtype)], grid=(b * h * n * D, 1, 1),
                 threadgroup=(256, 1, 1), output_shapes=[(b, h, n, D)], output_dtypes=[dtype])[0]

    stage_id = -1          # kvattn's stager for this format (0 t4, 1 fp8, 2 i8)

    def stage_tab(self):
        """Constants kvattn's stager reads: 16 signed levels (t4; nibble-indexed), then the 128 E4M3 magnitudes."""
        if getattr(self, "_stage", None) is None:
            lv = np.zeros(16, dtype=np.float32)
            if hasattr(self, "tab"):
                lv[:8], lv[8:] = self.tab[:8], -self.tab[:8]
            self._stage = mx.array(np.concatenate([lv, ref.e4m3_decode(np.arange(128))]).astype(np.float32))
        return self._stage

    # the NumPy definition (float32 in, records out; records in, float32 out)
    def encode_ref(self, x):
        raise NotImplementedError

    def decode_ref(self, c):
        raise NotImplementedError


class T4(Codec):
    nbytes, _src, _enc, _dec, stage_id = 74, "t4", _T4_ENC, _T4_DEC, 0

    def __init__(self, name, levels, clip=1.0):
        self.name, self.levels, self.clip = name, tuple(float(x) for x in levels), float(clip)
        self.tab = ref.table(levels, clip)
        self._mx_tab = None

    def _tabs(self, enc):
        if self._mx_tab is None:
            self._mx_tab = mx.array(self.tab)
        return [self._mx_tab]

    def encode_ref(self, x):
        return ref.t4_encode(x, self.tab)

    def decode_ref(self, c):
        return ref.t4_decode(c, self.tab)


class FP8(Codec):
    name, nbytes, _src, _enc, _dec, stage_id = "fp8", 132, "fp8", _FP8_ENC, _FP8_DEC, 1
    encode_ref = staticmethod(ref.fp8_encode)
    decode_ref = staticmethod(ref.fp8_decode)


class I8(Codec):
    name, nbytes, _src, _enc, _dec, stage_id = "i8", 136, "i8", _I8_ENC, _I8_DEC, 2
    encode_ref = staticmethod(ref.i8_encode)
    decode_ref = staticmethod(ref.i8_decode)
    _c = None

    def _tabs(self, enc):
        if I8._c is None:
            I8._c = mx.array(np.array([ref.C127], dtype=np.float32))
        return [I8._c] if enc else []


class Dense(Codec):
    """No packing: the side stays bf16 (256 bytes per vector)."""
    name, nbytes = "bf16", 2 * D

    def encode(self, x):
        return x

    def decode(self, c, dtype=mx.bfloat16):
        return c if c.dtype == dtype else c.astype(dtype)


CODECS = {"nvfp4": T4("nvfp4", ref.NVFP4_LEVELS), "fit4": T4("fit4", ref.FIT4_LEVELS, ref.FIT4_CLIP),
          "fp8": FP8(), "i8": I8(), "bf16": Dense()}
DEFAULT_PROFILE = "fit4"      # the fitted 4-bit table for keys and for values
PROFILES = {"nvfp4": ("nvfp4", "nvfp4"), "fit4": ("fit4", "fit4"), "balanced": ("fp8", "nvfp4"),
            "balanced-i8": ("i8", "nvfp4"), "fp8": ("fp8", "fp8"), "i8": ("i8", "i8")}


def profile(name):
    """(key codec, value codec) of a profile name, or of "K:V" codec names (e.g. "fp8:fit4", "bf16:nvfp4")."""
    k, v = PROFILES[name] if name in PROFILES else name.split(":")
    return CODECS[k], CODECS[v]


FETCHED = [0, 0]      # whole-history decodes of packed caches (calls, record rows): the slow read, counted
FETCH_HOOK = None     # called with the cache on each of them (kvpack's trace names the caller)


class Rows:
    """One side (keys or values) of a packed cache as a read-only [B, H, S, 128] array-like that decodes only the
    rows it is asked for. A prompt-cache writer that cuts the history into blocks (`x[:, :, a:b, :]`) then never
    holds the whole history as bf16. It is a snapshot: later appends to the cache do not change it."""

    ndim = 4

    def __init__(self, codec, rec, tail):
        self.codec, self.rec, self.tail = codec, rec, tail     # rec [B, H, P, bytes] or None; tail [B, H, T, 128]
        self.P = 0 if rec is None else rec.shape[2]
        self.shadow = None      # records of the first tail rows, when those rows were decoded from records
        self.dtype = tail.dtype
        self.shape = tuple(tail.shape[:2]) + (self.P + tail.shape[2], tail.shape[3])

    @property
    def size(self):
        return self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3]

    @property
    def nbytes(self):
        return self.size * self.dtype.size

    def __len__(self):
        return self.shape[0]

    def _span(self, idx):
        """An index as (first row, end row, the index with the row axis taken whole); rows None: not a plain range."""
        idx = idx if isinstance(idx, tuple) else (idx,)
        if any(i is Ellipsis for i in idx):
            e = next(j for j, i in enumerate(idx) if i is Ellipsis)
            idx = idx[:e] + (slice(None),) * (5 - len(idx)) + idx[e + 1:]
        idx = idx + (slice(None),) * (4 - len(idx))
        rows = idx[2]
        if not isinstance(rows, slice) or rows.step not in (None, 1):
            return None, None, idx
        a, b, _ = rows.indices(self.shape[2])
        return a, max(a, b), idx[:2] + (slice(None),) + idx[3:]

    def __getitem__(self, idx):
        a, b, idx = self._span(idx)
        if a is None:
            return self[:, :, :, :][idx]
        parts = []
        if a < self.P and a < b:
            parts.append(self.codec.decode(self.rec[..., a:min(b, self.P), :], self.dtype))
        if b > self.P:
            parts.append(self.tail[..., max(a, self.P) - self.P:b - self.P, :])
        out = self.tail[..., 0:0, :] if not parts else parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
        return out if all(isinstance(i, slice) and i == slice(None) for i in idx) else out[idx]

    def astype(self, dtype):
        return self[:, :, :, :].astype(dtype)



class PackedKV(KVCache):
    PACK_STEP = 4096        # rows the record arrays grow by at least (then by 1/8 of their size)

    def __init__(self, key_codec, value_codec, pack_min=32768, tail=1024, block=256, mirror=True, hold=0):
        super().__init__()
        self.kc, self.vc = key_codec, value_codec
        self.pack_min, self.tail, self.block, self.mirror = int(pack_min), int(tail), int(block), bool(mirror)
        # `hold` > 0: the exact rows a prompt ends with stay exact while up to `hold` rows are generated after
        # them, so that a prompt-cache block written after the reply still carries the prompt's exact tail.
        # `anchor` is where the last prefill chunk (an append of more than 16 rows) ended.
        self.hold, self.anchor = int(hold), 0
        # `ns`: the first ns tail rows came out of records (a restore that ended inside records, kvdisk.build) and
        # their records still sit in pk / pv right after row P: packing them takes those records back, so they
        # are not encoded a second time.
        self.ns = 0
        self.packed = False
        self.pk = self.pv = None        # records [B, H, capacity, nbytes]; rows [0, P) valid
        self.P = 0
        self.tk = self.tv = None        # exact rows [P, P + T) as bf16, [B, H, capacity, 128]
        self.T = 0

    # ---- dense arrays ---------------------------------------------------------------------------------------------
    # `keys` / `values` are KVCache's dense buffers while the cache is dense (or mirrored). Packed and storage-only,
    # reading them decodes the whole history (a lazy graph until evaluated): code outside attention that still
    # reads `cache.keys` (a prompt-cache writer, a batch merge) gets correct bf16 instead of None.
    @property
    def keys(self):
        d = self.__dict__
        return self.fetch()[0] if d.get("packed") and not d.get("mirror") else d.get("_dk")

    @keys.setter
    def keys(self, v):
        self.__dict__["_dk"] = v

    @property
    def values(self):
        d = self.__dict__
        return self.fetch()[1] if d.get("packed") and not d.get("mirror") else d.get("_dv")

    @values.setter
    def values(self, v):
        self.__dict__["_dv"] = v

    @classmethod
    def adopt(cls, kv, key_codec, value_codec, pack_min=32768, tail=1024, block=256, hold=0):
        """Turn a plain mlx-lm KVCache into a PackedKV in place (same object, so every list that holds it sees the
        change). It stays dense until its next append; storage only (no mirror)."""
        d = kv.__dict__
        k, v = d.pop("keys", None), d.pop("values", None)
        kv.__class__ = cls
        d.update(_dk=k, _dv=v, kc=key_codec, vc=value_codec, pack_min=int(pack_min), tail=int(tail), block=int(block),
                 mirror=False, packed=False, pk=None, pv=None, P=0, tk=None, tv=None, T=0, hold=int(hold), anchor=0, ns=0)
        return kv

    def filter(self, batch_indices):
        """oMLX's singleton pass-through for a one-request batch layer: keep the row or drop everything."""
        try:
            n = len(batch_indices)
        except TypeError:
            n = int(getattr(batch_indices, "shape", (0,))[0] or 0)
        if n == 0:
            self.keys = self.values = None
            self.pk = self.pv = self.tk = self.tv = None
            self.P = self.T = self.offset = 0
            self.packed = False
        elif n != 1:
            raise NotImplementedError("PackedKV.filter only supports singleton pass-through")

    def extract(self, idx):
        if int(idx) != 0:
            raise IndexError("PackedKV singleton cache only has row 0")
        return self

    # ---- the tail and the records -------------------------------------------------------------------------------
    def _tail_append(self, keys, values):
        n = keys.shape[2]
        if self.tk is None or self.T + n > self.tk.shape[2]:
            cap = self.T + n + self.tail + min(self.block, 1024)
            shp = (keys.shape[0], keys.shape[1], cap, keys.shape[3])
            nk, nv = mx.zeros(shp, keys.dtype), mx.zeros(shp[:3] + (values.shape[3],), values.dtype)
            if self.T:
                nk[..., :self.T, :] = self.tk[..., :self.T, :]
                nv[..., :self.T, :] = self.tv[..., :self.T, :]
            self.tk, self.tv = nk, nv
        self.tk[..., self.T:self.T + n, :] = keys
        self.tv[..., self.T:self.T + n, :] = values
        self.T += n

    @staticmethod
    def _rec_append(buf, used, rec, step):
        n = rec.shape[2]
        if buf is None or used + n > buf.shape[2]:
            grow = ((max(n, used // 8) + step - 1) // step) * step      # geometric: at most 1/8 slack, few copies
            new = mx.zeros(rec.shape[:2] + (used + grow, rec.shape[3]), rec.dtype)
            if used:
                new[..., :used, :] = buf[..., :used, :]
            buf = new
        buf[..., used:used + n, :] = rec
        return buf

    def _pack(self, n):
        """Encode the oldest n tail rows into records."""
        if n <= 0:
            return
        m = min(n, self.__dict__.get("ns", 0))          # rows whose records are already in place after row P
        if n > m:
            k, v = self.tk[..., m:n, :], self.tv[..., m:n, :]
            rk, rv = self.kc.encode(k), self.vc.encode(v)
            self.pk = self._rec_append(self.pk, self.P + m, rk, self.PACK_STEP)
            self.pv = self._rec_append(self.pv, self.P + m, rv, self.PACK_STEP)
            if self.mirror:         # the dense shadow now holds what the records decode to
                self.keys[..., self.P + m:self.P + n, :] = self.kc.decode(rk, self.keys.dtype)
                self.values[..., self.P + m:self.P + n, :] = self.vc.decode(rv, self.values.dtype)
        self.ns = self.__dict__.get("ns", 0) - m
        rest = self.T - n
        if self.tk.shape[2] > rest + 2 * (self.tail + min(self.block, 1024)):    # a prefill chunk's buffer: shrink it
            cap = rest + self.tail + min(self.block, 1024)
            nk = mx.zeros(self.tk.shape[:2] + (cap, self.tk.shape[3]), self.tk.dtype)
            nv = mx.zeros(self.tv.shape[:2] + (cap, self.tv.shape[3]), self.tv.dtype)
            if rest:
                nk[..., :rest, :] = self.tk[..., n:self.T, :]
                nv[..., :rest, :] = self.tv[..., n:self.T, :]
            self.tk, self.tv = nk, nv
        elif rest:
            self.tk[..., :rest, :] = self.tk[..., n:self.T, :]
            self.tv[..., :rest, :] = self.tv[..., n:self.T, :]
        self.P += n
        self.T = rest
        mx.eval(self.pk, self.pv, self.tk, self.tv)

    def _to_packed(self):
        """Dense to packed: all but the newest `tail` rows are encoded straight from the dense arrays."""
        dk, dv = self.__dict__.get("_dk"), self.__dict__.get("_dv")
        self.packed = True
        self.P = self.T = 0
        self.tk = self.tv = None
        S = self.offset
        if S:
            n = max(0, S - self.tail)
            k, v = dk[..., :S, :], dv[..., :S, :]
            self._tail_append(k[..., n:, :], v[..., n:, :])
            if n:
                rk, rv = self.kc.encode(k[..., :n, :]), self.vc.encode(v[..., :n, :])
                self.pk = self._rec_append(self.pk, 0, rk, self.PACK_STEP)
                self.pv = self._rec_append(self.pv, 0, rv, self.PACK_STEP)
                if self.mirror:
                    dk[..., :n, :] = self.kc.decode(rk, dk.dtype)
                    dv[..., :n, :] = self.vc.decode(rv, dv.dtype)
                self.P = n
            mx.eval(self.pk, self.pv, self.tk, self.tv)
        if not self.mirror:
            self.keys = self.values = None
        self.anchor, self.ns = S, 0

    def _pack_due(self):
        """Pack the tail rows that are due: all but the newest `tail`; with `hold`, the rows from `anchor - tail` on
        stay exact until more than `hold` rows have followed the anchor (then a window of `tail + hold` rows does)."""
        S = self.P + self.T
        limit = S - self.tail
        if self.hold:
            limit = min(limit, max(self.anchor - self.tail, limit - self.hold))
        if limit - self.P >= self.block:
            self._pack(limit - self.P)

    def flush(self, keep=None):
        """Encode tail rows now, all but the newest `keep` (default: the configured tail)."""
        if not self.packed:
            self._to_packed()
        self._pack(self.T - (self.tail if keep is None else keep))

    # ---- the KVCache interface ----------------------------------------------------------------------------------
    def update_and_fetch(self, keys, values):
        if not self.packed:
            if self.offset < self.pack_min:
                return super().update_and_fetch(keys, values)
            self._to_packed()
        self._pack_due()
        self._tail_append(keys, values)
        if keys.shape[2] > 16:
            self.anchor = self.P + self.T
        if self.mirror:
            return super().update_and_fetch(keys, values)
        self.offset += keys.shape[2]
        return self.fetch()

    def append(self, keys, values):
        """update_and_fetch without the fetch: for attention that reads records and tail in place (kvattn.py).
        Returns False while the cache is dense (the caller then takes the ordinary path)."""
        if not self.packed:
            if self.offset < self.pack_min:
                return False
            self._to_packed()
        self._pack_due()
        self._tail_append(keys, values)
        if keys.shape[2] > 16:
            self.anchor = self.P + self.T
        if self.mirror:
            super().update_and_fetch(keys, values)
        else:
            self.offset += keys.shape[2]
        return True

    def fetch(self, dtype=None):
        """Keys and values as bf16 [B, H, S, 128]: the records decoded, then the tail (the slow, correct read)."""
        if not self.packed:
            return self.keys_and_values()
        FETCHED[0] += 1
        FETCHED[1] += self.P
        if FETCH_HOOK is not None:
            FETCH_HOOK(self)
        tk, tv = self.tk[..., :self.T, :], self.tv[..., :self.T, :]
        if not self.P:
            return tk, tv
        hk = self.kc.decode(self.pk[..., :self.P, :], dtype or tk.dtype)
        hv = self.vc.decode(self.pv[..., :self.P, :], dtype or tv.dtype)
        return mx.concatenate([hk, tk], axis=2), mx.concatenate([hv, tv], axis=2)

    def keys_and_values(self):
        if self.packed and not self.mirror:
            return self.fetch()
        return super().keys_and_values()

    def rows(self, cls=Rows):
        """(keys, values) as `Rows`: the history readable block by block without decoding all of it. The record and
        tail views are evaluated here, so that another thread can slice them."""
        assert self.packed
        rk = None if not self.P else self.pk[..., :self.P, :]
        rv = None if not self.P else self.pv[..., :self.P, :]
        tk, tv = self.tk[..., :self.T, :], self.tv[..., :self.T, :]
        ns = min(self.__dict__.get("ns", 0), self.T)
        sk = self.pk[..., self.P:self.P + ns, :] if ns else None      # records of the first ns tail rows
        sv = self.pv[..., self.P:self.P + ns, :] if ns else None
        mx.eval(*[x for x in (rk, rv, tk, tv, sk, sv) if x is not None])
        k, v = cls(self.kc, rk, tk), cls(self.vc, rv, tv)
        k.shadow, v.shadow = sk, sv
        return k, v

    def size(self):
        return self.offset

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        if self.packed:
            d = min(n, self.T)
            self.T -= d
            self.P -= n - d            # records are independent rows: dropping them is exact
            self.anchor = min(self.anchor, self.offset)
            self.ns = 0 if n > d else min(self.__dict__.get("ns", 0), self.T)
        return n

    def empty(self):
        return self.offset == 0 and self.__dict__.get("_dk") is None and self.pk is None

    @property
    def nbytes(self):
        """Bytes allocated for this cache: record and tail buffers when packed (the M1 mirror is a debugging copy
        and is not counted)."""
        if not self.packed:
            return super().nbytes
        return sum(x.nbytes for x in (self.pk, self.pv, self.tk, self.tv) if x is not None)

    @property
    def state(self):
        if not self.packed:
            return self.keys, self.values, self.offset
        z = (lambda a, n: None if a is None else a[..., :n, :])
        return z(self.pk, self.P), z(self.pv, self.P), z(self.tk, self.T), z(self.tv, self.T)

    @state.setter
    def state(self, v):
        if len(v) == 3:
            self.packed = False
            self.keys, self.values, self.offset = v
            self.pk = self.pv = self.tk = self.tv = None
            self.P = self.T = 0
            return
        pk, pv, tk, tv = v
        self.packed = True
        self.pk, self.pv, self.tk, self.tv = pk, pv, tk, tv
        self.P = 0 if pk is None else pk.shape[2]
        self.T = 0 if tk is None else tk.shape[2]
        self.offset = self.anchor = self.P + self.T
        self.ns = 0
        self.keys = self.values = None
        if self.__dict__.get("mirror"):         # (a cache made by mlx-lm's from_state has no fields yet)
            self.keys, self.values = self.fetch()

    @property
    def meta_state(self):
        return (self.kc.name, self.vc.name, str(self.pack_min), str(self.tail), str(self.block), str(int(self.packed)))

    @meta_state.setter
    def meta_state(self, v):
        self.kc, self.vc = CODECS[v[0]], CODECS[v[1]]
        self.pack_min, self.tail, self.block = int(v[2]), int(v[3]), int(v[4])


def wrap(cache, fmt, pack_min=None, tail=None, block=256, mirror=True, visits=None):
    """Replace the KVCache of each full-attention visit (or of `visits`, indices 0-7) in a fresh prompt cache.

    `fmt`: a profile or "K:V" codec names, or a list with one such name per visit (None: that visit stays dense)."""
    pack_min = int(os.environ.get("INKLING_KV_PACK_MIN", "32768")) if pack_min is None else pack_min
    tail = int(os.environ.get("INKLING_KV_TAIL", "1024")) if tail is None else tail
    idx = [i for i, c in enumerate(cache) if type(c) is KVCache]
    for n, i in enumerate(idx):
        f = fmt[n] if isinstance(fmt, (list, tuple)) else fmt
        if f is None or (visits is not None and n not in visits):
            continue
        kc, vc = profile(f)
        cache[i] = PackedKV(kc, vc, pack_min=pack_min, tail=tail, block=block, mirror=mirror)
    return cache
