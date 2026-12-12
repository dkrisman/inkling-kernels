"""NumPy reference of the packed KV formats (kvcore.py): the definition the Metal codec kernels must match bit for bit.

One KV-head vector of one token (128 values, bf16) is one record; records are independent.

  t4    4-bit table code, 74 bytes: 64 bytes of nibbles (value 2i in the low nibble, 2i+1 in the high one; bit 3 the
        sign, bits 0-2 an index into 8 ascending magnitudes), 8 block scales (E4M3, one per 16 values), 1 signed
        byte: the vector's exponent ev, 1 spare byte (0).
        value = sign x level[index] x e4m3(block scale) x 2^ev
        NVFP4 is the table (0, .5, 1, 1.5, 2, 3, 4, 6); a fitted table has its top level at `clip` x the block maximum.
  fp8   MXFP8, 132 bytes: 128 E4M3 codes (bit 7 the sign), 4 block exponents (E8M0, one per 32 values).
        value = e4m3(code) x 2^(exponent byte - 127)
  i8    block-scaled 8-bit integers, 136 bytes: 128 signed bytes, 4 block scales (fp16, little-endian, one per 32
        values).  value = integer x scale

Encoders round to nearest, ties to even, on exact integer arithmetic where a tie can occur, so that NumPy on the CPU
and Metal on the GPU agree on every byte. All arithmetic is float32; the inputs are bf16 values (exact in float32).
"""
import numpy as np

NVFP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# A least-error grid of 8 magnitudes for Inkling 2 Mini's keys and values (research/kvcore/kvfit.py; keys, values
# and the 8 visits fit the same grid within 0.003). On samples of the public model this table's relative RMS error
# is that of a table fitted to those samples, 0.074, against 0.095 for NVFP4's grid. Fractions of clip x the
# block maximum.
FIT4_LEVELS = (0.0497, 0.1531, 0.2619, 0.3786, 0.5059, 0.6477, 0.8091, 1.0)
FIT4_CLIP = 0.9832
TINY = np.float32(2.0 ** -100)      # below this a block or vector counts as zero
C127 = np.float32(1.0 / 127.0)


def table(levels, clip=1.0):
    """The 16 float32 constants a t4 codec is defined by: 8 levels, 7 thresholds (midpoints), clip / top level."""
    lv = np.asarray(levels, dtype=np.float32)
    mids = ((lv[1:].astype(np.float64) + lv[:-1]) / 2).astype(np.float32)
    return np.concatenate([lv, mids, [np.float32(clip / float(lv[-1]))]]).astype(np.float32)


def pow2(e):
    return ((np.asarray(e, dtype=np.int32) + 127).astype(np.uint32) << np.uint32(23)).view(np.float32)


def _exp_mant(u):
    b = np.ascontiguousarray(u, dtype=np.float32).view(np.uint32)
    return ((b >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) - 127, b & np.uint32(0x7FFFFF)


def _m3(m):
    """A 23-bit mantissa rounded to 3 bits, ties to even: 0..8 (8 = carry into the exponent)."""
    return ((m + np.uint32((1 << 19) - 1) + ((m >> np.uint32(20)) & np.uint32(1))) >> np.uint32(20)).astype(np.int32)


def e4m3_encode(u):
    """u >= 0 (float32) to the nearest E4M3 magnitude code 0..0x7E (0x7E = 448, the largest; no NaN code)."""
    u = np.asarray(u, dtype=np.float32)
    e, m = _exp_mant(u)
    m3 = _m3(m)
    e2 = e + (m3 == 8)
    m3 = np.where(m3 == 8, 0, m3)
    code = ((e2 + 7) << 3) | m3
    code = np.where((e2 > 8) | ((e2 == 8) & (m3 == 7)), 0x7E, code)
    k = np.rint(u * np.float32(512.0))                       # subnormals: steps of 2^-9
    sub = np.where(k >= 8, 8, k.astype(np.int32))
    return np.where(e < -6, sub, code).astype(np.uint8)


def e4m3_decode(c):
    c = np.asarray(c).astype(np.int32)
    e, m = (c >> 3) & 15, c & 7
    return np.where(e == 0, m.astype(np.float32) * np.float32(2.0 ** -9),
                    (8 + m).astype(np.float32) * pow2(np.maximum(e, 1) - 10)).astype(np.float32)


def to_bf16_bits(f):
    """float32 to bf16 bits, round to nearest even (what MLX's Metal cast does)."""
    b = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((b + ((b >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)) >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(u):
    return (np.asarray(u).astype(np.uint32) << np.uint32(16)).view(np.float32)


# ---- t4 ---------------------------------------------------------------------------------------------------------

def t4_encode(x, tab):
    """x float32 [..., 128] -> uint8 [..., 74]."""
    x = np.asarray(x, dtype=np.float32)
    lead = x.shape[:-1]
    mids, ct = tab[8:15], tab[15]
    a = np.abs(x).reshape(*lead, 8, 16)
    bm = a.max(-1)
    t = (bm.max(-1) * ct).astype(np.float32)
    live = t >= TINY
    ev = np.where(live, np.clip(_exp_mant(t)[0] - 7, -100, 100), 0).astype(np.int32)
    u = ((bm * ct).astype(np.float32) * pow2(-ev)[..., None]).astype(np.float32)
    sb = np.where(live[..., None], e4m3_encode(u), 0).astype(np.uint8)
    s = (e4m3_decode(sb) * pow2(ev)[..., None]).astype(np.float32)             # [..., 8]
    thr = (mids * s[..., None]).astype(np.float32)                              # [..., 8, 7]
    idx = (a[..., None] >= thr[..., None, :]).sum(-1)
    idx = np.where(s[..., None] > 0, idx, 0)
    nib = (idx | ((x.reshape(*lead, 8, 16) < 0) << 3)).reshape(*lead, 64, 2).astype(np.uint8)
    codes = nib[..., 0] | (nib[..., 1] << 4)
    out = np.zeros((*lead, 74), dtype=np.uint8)
    out[..., :64] = codes
    out[..., 64:72] = sb
    out[..., 72] = ev.astype(np.int8).view(np.uint8)
    return out


def t4_decode(c, tab):
    """uint8 [..., 74] -> float32 [..., 128] (before any rounding to bf16)."""
    c = np.asarray(c, dtype=np.uint8)
    lead = c.shape[:-1]
    nib = np.stack([c[..., :64] & 15, c[..., :64] >> 4], axis=-1).reshape(*lead, 8, 16)
    ev = c[..., 72].view(np.int8).astype(np.int32)
    s = (e4m3_decode(c[..., 64:72]) * pow2(ev)[..., None]).astype(np.float32)
    val = (tab[:8][nib & 7] * s[..., None]).astype(np.float32)
    return np.where(nib & 8, -val, val).reshape(*lead, 128).astype(np.float32)


# ---- fp8 --------------------------------------------------------------------------------------------------------

def fp8_encode(x):
    """x float32 [..., 128] -> uint8 [..., 132]."""
    x = np.asarray(x, dtype=np.float32)
    lead = x.shape[:-1]
    a = np.abs(x).reshape(*lead, 4, 32)
    bm = a.max(-1)
    live = bm >= TINY
    e, m = _exp_mant(bm)
    X = np.where(live, np.clip(e - 8 + (_m3(m) >= 7), -126, 126), 0).astype(np.int32)   # the rounded maximum <= 448
    code = e4m3_encode((a * pow2(-X)[..., None]).astype(np.float32))
    code = np.where(live[..., None] & (a >= TINY), code, 0).astype(np.uint8)
    code = code | (((x.reshape(*lead, 4, 32) < 0) & (code != 0)).astype(np.uint8) << 7)
    out = np.zeros((*lead, 132), dtype=np.uint8)
    out[..., :128] = code.reshape(*lead, 128)
    out[..., 128:] = (X + 127).astype(np.uint8)
    return out


def fp8_decode(c):
    c = np.asarray(c, dtype=np.uint8)
    lead = c.shape[:-1]
    code = c[..., :128].reshape(*lead, 4, 32)
    val = (e4m3_decode(code & 0x7F) * pow2(c[..., 128:].astype(np.int32) - 127)[..., None]).astype(np.float32)
    return np.where(code & 0x80, -val, val).reshape(*lead, 128).astype(np.float32)


# ---- i8 ---------------------------------------------------------------------------------------------------------

def i8_encode(x):
    """x float32 [..., 128] -> uint8 [..., 136]."""
    x = np.asarray(x, dtype=np.float32)
    lead = x.shape[:-1]
    a = np.abs(x).reshape(*lead, 4, 32)
    t = (a.max(-1) * C127).astype(np.float32)
    bits = (t.view(np.uint32) + np.uint32(0x1FFF)) & np.uint32(0xFFFFE000)       # up to a 10-bit mantissa (fp16)
    s = np.clip(bits.view(np.float32), np.float32(2.0 ** -14), np.float32(65504.0)).astype(np.float32)
    sv = s[..., None]
    two = (a + a).astype(np.float32)
    q = np.clip(np.floor(a / sv + np.float32(0.5)), 0, 127).astype(np.int32)     # a start; made exact below
    for _ in range(2):
        q = q + ((2 * q + 1).astype(np.float32) * sv <= two)
    for _ in range(2):
        q = q - ((q > 0) & ((2 * q - 1).astype(np.float32) * sv > two))
    q = q - ((q > 0) & ((q & 1) == 1) & ((2 * q - 1).astype(np.float32) * sv == two))   # ties to even
    q = np.minimum(q, 127)
    out = np.zeros((*lead, 136), dtype=np.uint8)
    out[..., :128] = np.where(x.reshape(*lead, 4, 32) < 0, -q, q).astype(np.int8).reshape(*lead, 128).view(np.uint8)
    out[..., 128:] = np.ascontiguousarray(s.astype("<f2")).view(np.uint8).reshape(*lead, 8)
    return out


def i8_decode(c):
    c = np.asarray(c, dtype=np.uint8)
    lead = c.shape[:-1]
    q = c[..., :128].view(np.int8).astype(np.float32).reshape(*lead, 4, 32)
    s = np.ascontiguousarray(c[..., 128:]).view("<f2").astype(np.float32)
    return (q * s[..., None]).reshape(*lead, 128).astype(np.float32)
