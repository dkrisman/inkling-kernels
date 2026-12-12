#!/usr/bin/env python3
"""kvcore: the packed KV codecs against their NumPy definition, bit for bit, and the PackedKV cache's bookkeeping.

  $OMLX_PY -I tests/test_kvcore.py                 (random and adversarial bf16 data)
  $OMLX_PY -I tests/test_kvcore.py CAPTURE.npz     (also keys and values captured from the model: arrays k*, v*)

1. Codecs (nvfp4, fit4, fp8, i8): the Metal encoder's records equal kvcore_ref's on every byte; the Metal decoder's
   bf16 equals the reference's float32 rounded to bf16; relative error of each format on Gaussian data.
2. PackedKV: dense under pack_min is KVCache bit for bit; packed with a mirror returns exactly what the storage-only
   cache decodes; the tail rows are exact; trim, state round trip, the crossing of pack_min, block-wise packing.
"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import kvcore  # noqa: E402
import kvcore_ref as ref  # noqa: E402
from mlx_lm.models.cache import KVCache  # noqa: E402

mx.random.seed(11)
rng = np.random.default_rng(11)
bad = total = 0


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    if not ok or note:
        print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


def bits(a):
    return np.array(a.view(mx.uint16))


def datasets():
    out = {}
    out["normal"] = mx.random.normal((1, 8, 3000, 128))
    x = mx.random.normal((2, 8, 700, 128)) * mx.exp(3.0 * mx.random.normal((2, 8, 700, 1)))      # vector scales over e^±9
    out["scaled"] = x * mx.exp(1.5 * mx.random.normal((2, 8, 700, 128)))                           # heavy tails inside a block
    z = np.array(mx.random.normal((1, 8, 600, 128)))
    z[:, :, ::7, 16:48] = 0.0                # zero blocks
    z[:, :, ::11] = 0.0                      # zero vectors
    z[:, :, 1::13, :] *= 1e-6                # tiny
    z[:, :, 2::13, :] *= 3e4                 # large
    z[:, :, 3::13, ::16] = 448.0             # exact grid values, ties
    z[:, :, 4::13, :] = np.round(z[:, :, 4::13, :] * 4) / 4
    z[:, :, 5::13, :] = np.sign(z[:, :, 5::13, :]) * 2.0 ** np.round(3 * z[:, :, 5::13, :])   # powers of two
    out["edge"] = mx.array(z)
    # every bf16 magnitude pattern of a few exponents against block maxima near grid boundaries (ties to even)
    m = (np.arange(128, dtype=np.uint32) | 0x80)[None, :] * np.float32(2.0 ** -7)                 # 1.0 .. 1.992
    rows = [m * np.float32(2.0 ** e) for e in range(-12, 4)]
    t = np.stack(rows, 0).reshape(1, 1, 16, 128).repeat(8, 1).astype(np.float32)
    t = np.concatenate([t, t[..., ::-1], np.roll(t, 5, -1) * np.float32(-1.0)], 2)
    out["ties"] = mx.array(t)
    return {k: v.astype(mx.bfloat16) for k, v in out.items()}


data = datasets()
if len(sys.argv) > 1:
    z = np.load(sys.argv[1])
    for k in z.files:
        if k[0] in "kv":
            data[f"model {k}"] = mx.array(z[k]).view(mx.bfloat16) if z[k].dtype == np.uint16 else mx.array(z[k]).astype(mx.bfloat16)

print("codec          data      bytes/vec  rel. error   records = reference   decode = reference")
for name in ("nvfp4", "fit4", "fp8", "i8"):
    c = kvcore.CODECS[name]
    for dn, x in data.items():
        xf = ref.from_bf16_bits(bits(x))
        rec = c.encode(x)
        dec = c.decode(rec)
        mx.eval(rec, dec)
        rec_ref = c.encode_ref(xf)
        dec_ref = c.decode_ref(rec_ref)
        e_ok = np.array_equal(np.array(rec), rec_ref)
        d_ok = np.array_equal(bits(dec), ref.to_bf16_bits(dec_ref))
        err = float(np.sqrt(((dec_ref - xf) ** 2).sum() / max((xf ** 2).sum(), 1e-30)))
        nbad = int((np.array(rec) != rec_ref).sum())
        check(f"{name:8s} {dn:10s}", e_ok and d_ok,
              f"{c.nbytes:5d}   {100 * err:8.3f}%   {'yes' if e_ok else f'NO ({nbad} bytes)'}   {'yes' if d_ok else 'NO'}")
        # a strided input (a slice of a larger buffer, as the cache passes) encodes the same
        if dn == "normal":
            big = mx.concatenate([x, x], axis=2)
            check(f"{name} strided input", bool(mx.array_equal(c.encode(big[..., 100:900, :]), rec[..., 100:900, :])))
            check(f"{name} strided records", bool(mx.array_equal(c.decode(rec[..., 50:650, :]), dec[..., 50:650, :])))
            if name in ("nvfp4", "fp8"):     # decoded values sit on the grid: packing them again changes nothing
                check(f"{name} values idempotent", bool(mx.array_equal(c.decode(c.encode(dec)), dec)))

# the simulation's NVFP4 (research/kvcore/kvsim.py) is this codec's decode on ordinary data
sys.path.append(str(Path(__file__).resolve().parents[1] / "research" / "kvcore"))
import kvsim  # noqa: E402
x = data["normal"]
check("nvfp4 = kvsim.nvfp4 on Gaussian data", bool(mx.array_equal(kvsim.nvfp4(x), kvcore.CODECS["nvfp4"].decode(kvcore.CODECS["nvfp4"].encode(x)))))


# ---- PackedKV -----------------------------------------------------------------------------------------------------
def feed(cache, k, v, sizes):
    at = 0
    out = None
    for n in sizes:
        out = cache.update_and_fetch(k[..., at:at + n, :], v[..., at:at + n, :])
        mx.eval(out)
        at += n
    return out, at


S = 5000
k = mx.random.normal((1, 8, S, 128)).astype(mx.bfloat16)
v = mx.random.normal((1, 8, S, 128)).astype(mx.bfloat16)
sizes = [2048, 2048] + [1] * 300 + [3, 4, 16] * 10 + [1] * 200
for prof in ("nvfp4", "balanced", "fp8", "balanced-i8", "bf16:nvfp4"):
    kc, vc = kvcore.profile(prof)
    # dense below pack_min: mlx-lm's KVCache, bit for bit
    a, b = kvcore.PackedKV(kc, vc, pack_min=10**9), KVCache()
    (ka, va), n = feed(a, k, v, sizes)
    (kb, vb), _ = feed(b, k, v, sizes)
    check(f"{prof}: dense state = KVCache", bool(mx.array_equal(ka, kb) & mx.array_equal(va, vb)) and not a.packed and a.offset == b.offset)
    # packed from the start: mirror and storage-only agree, the tail is exact, the history is the codec's decode
    m = kvcore.PackedKV(kc, vc, pack_min=0, tail=256, block=256, mirror=True)
    s = kvcore.PackedKV(kc, vc, pack_min=0, tail=256, block=256, mirror=False)
    (km, vm), n = feed(m, k, v, sizes)
    (ks, vs), _ = feed(s, k, v, sizes)
    check(f"{prof}: mirror = storage-only", bool(mx.array_equal(km, ks) & mx.array_equal(vm, vs)) and m.P == s.P and m.T == s.T)
    P, T = m.P, m.T
    check(f"{prof}: rows", m.offset == n == P + T and km.shape[2] == n and 256 <= T - 1 < 512 + 16, f"P {P} T {T}")
    check(f"{prof}: tail exact", bool(mx.array_equal(km[..., P:, :], k[..., P:n, :]) & mx.array_equal(vm[..., P:, :], v[..., P:n, :])))
    check(f"{prof}: history = decode(encode)", bool(mx.array_equal(km[..., :P, :], kc.decode(kc.encode(k[..., :P, :])))
                                                    & mx.array_equal(vm[..., :P, :], vc.decode(vc.encode(v[..., :P, :])))))
    # trim into the tail, then into the records; then append again
    for c_ in (m, s):
        c_.trim(100)
        c_.trim(T + 50)
    ko, vo = m.update_and_fetch(k[..., :7, :], v[..., :7, :])
    ko2, vo2 = s.update_and_fetch(k[..., :7, :], v[..., :7, :])
    want = n - 150 - T + 7
    check(f"{prof}: trim", m.offset == s.offset == want and ko.shape[2] == want and bool(mx.array_equal(ko, ko2) & mx.array_equal(vo, vo2))
          and bool(mx.array_equal(ko[..., :P - 150, :], km[..., :P - 150, :])) and bool(mx.array_equal(ko[..., -7:, :], k[..., :7, :])))
    # state round trip into a new cache (storage-only and mirror)
    saved, meta = s.state, s.meta_state
    for mir in (False, True):
        r = kvcore.PackedKV(kvcore.CODECS["bf16"], kvcore.CODECS["bf16"], mirror=mir)
        r.meta_state = meta
        r.state = saved
        kr, vr = r.update_and_fetch(k[..., 7:9, :], v[..., 7:9, :])
        ke, ve = (m if mir else s).update_and_fetch(k[..., 7:9, :], v[..., 7:9, :])
        check(f"{prof}: state round trip (mirror {mir})", r.offset == want + 2 and bool(mx.array_equal(kr, ke) & mx.array_equal(vr, ve)))
    # crossing pack_min: dense until 4096 rows, then packed; bytes held
    x_ = kvcore.PackedKV(kc, vc, pack_min=4096, tail=256, block=256, mirror=False)
    (kx, vx), n2 = feed(x_, k, v, [2048, 1024, 1024] + [1] * 600)
    y_ = kvcore.PackedKV(kc, vc, pack_min=0, tail=256, block=256, mirror=False)
    y_.update_and_fetch(k[..., :4096, :], v[..., :4096, :])
    (ky, vy), _ = feed(y_, k[..., 4096:, :], v[..., 4096:, :], [1] * 600)
    check(f"{prof}: crossing pack_min", x_.packed and x_.offset == n2 == y_.offset and bool(mx.array_equal(kx[..., :3800, :], ky[..., :3800, :]))
          and bool(mx.array_equal(kx[..., -256:, :], k[..., n2 - 256:n2, :])),
          f"{x_.nbytes / n2 / 1024 * 8:.1f} KB per token for 8 visits (dense {8 * 8 * 128 * 4 / 1024:.1f})")
    # flush with an overlapping shift (keep more rows than are packed)
    f_ = kvcore.PackedKV(kc, vc, pack_min=0, tail=256, block=10**9, mirror=False)
    f_.update_and_fetch(k[..., :1000, :], v[..., :1000, :])
    f_.flush(keep=900)
    f_.flush(keep=700)
    kf, vf = f_.fetch()
    check(f"{prof}: flush(keep)", f_.P == 300 and f_.T == 700 and bool(mx.array_equal(kf[..., 300:, :], k[..., 300:1000, :]))
          and bool(mx.array_equal(kf[..., :300, :], kc.decode(kc.encode(k[..., :300, :])))))

print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
