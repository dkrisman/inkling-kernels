#!/usr/bin/env python3
"""kvdisk.py: packed prompt-cache blocks. What a packed cache writes block by block, and that the cache rebuilt
from the blocks equals the live one byte for byte.

  $OMLX_PY -I tests/test_kvdisk.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx  # noqa: E402
from mlx_lm.models.cache import KVCache  # noqa: E402

import kvcore  # noqa: E402
import kvdisk  # noqa: E402

mx.random.seed(5)
bad = total = 0
BS = 2048           # the server's block size


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


def rand(n):
    return (mx.random.normal((1, 8, n, 128)) * 0.7).astype(mx.bfloat16)


def grow(kv, n, step=1):
    """Append n rows the way decode (step 1) or prefill (step 2048) does."""
    done = 0
    while done < n:
        m = min(step, n - done)
        k, v = rand(m), rand(m)
        if kv.packed or kv.offset + m >= kv.pack_min:
            kv.append(k, v) if kv.packed else (KVCache.update_and_fetch(kv, k, v), kv._to_packed())
        else:
            KVCache.update_and_fetch(kv, k, v)
        done += m


def cut(kv, end=None, start=0, tail_terminal=True):
    """What oMLX's writer takes from the cache: blocks of BS rows from `start` to `end` (a partial last block only
    as a tail terminal), keys and values."""
    end = kv.offset if end is None else end
    rk, rv = (r.until(end) for r in kvdisk.rows(kv))
    out = []
    for a in range(start, end, BS):
        b = min(a + BS, end)
        if b - a < BS and not tail_terminal:
            break
        out.append((rk[:, :, a:b, :], rv[:, :, a:b, :]))
    mx.eval(out)
    return out


def same(a, b):
    return (a.packed and b.packed and a.P == b.P and a.T == b.T and a.offset == b.offset
            and all(bool(mx.array_equal(x, y)) for x, y in ((a.pk[..., :a.P, :], b.pk[..., :b.P, :]), (a.pv[..., :a.P, :], b.pv[..., :b.P, :]),
                                                             (a.tk[..., :a.T, :], b.tk[..., :b.T, :]), (a.tv[..., :a.T, :], b.tv[..., :b.T, :]))))


def restore(blocks, kc, vc, pack_min=4096):
    return kvdisk.build(kc, vc, [k for k, _ in blocks], [v for _, v in blocks], pack_min=pack_min, tail=1024, block=256)


for prof in ("fit4", "balanced", "fp8", "balanced-i8"):
    kc, vc = kvcore.profile(prof)
    live = kvcore.PackedKV(kc, vc, pack_min=4096, tail=1024, block=256, mirror=False)
    grow(live, 6144, step=2048)
    grow(live, 3000 + 77)                                  # 9,221 rows: 4 full blocks and 1,029 more
    S1 = live.offset
    b1 = cut(live)
    kinds = [str(k.dtype).split(".")[-1] for k, _ in b1]
    check(f"{prof}: full blocks are records, the last block a container", kinds == ["uint8"] * 4 + ["uint16"]
          and all(k.shape[:3] == (1, 8, BS) and k.shape[3] == kc.nbytes and v.shape[3] == vc.nbytes for k, v in b1[:4])
          and b1[4][0].shape[2] == S1 - 4 * BS, f"P {live.P} T {live.T}; container width {b1[4][0].shape[3]}")
    rec, exact = kvdisk.parse(b1[4][0], kc.nbytes)
    check(f"{prof}: the container holds the block's records and the whole exact tail", exact.shape[2] == live.T
          and bool(mx.array_equal(exact, live.tk[..., :live.T, :])) and rec.shape[2] == S1 - 4 * BS)
    r1 = restore(b1, kc, vc)
    check(f"{prof}: restored at the stored end equals the live cache", type(r1) is kvcore.PackedKV and same(r1, live))

    # the live cache goes on; the next store writes only the blocks that are new, the old terminal is replaced
    grow(live, 2048 + 600)
    grow(r1, 0)
    b2 = b1[:4] + cut(live, start=4 * BS)
    r2 = restore(b2, kc, vc)
    check(f"{prof}: blocks of two stores restore the later live cache (tail rows stored as records stay valid)", same(r2, live),
          f"{len(b2)} blocks, P {live.P} T {live.T}")

    # a prompt that leaves the stored one early: the restore ends inside records
    r3 = restore(b2[:3], kc, vc)
    want_t = kc.decode(live.pk[..., 3 * BS - 1024:3 * BS, :])
    check(f"{prof}: a restore that ends inside records has a decoded tail", type(r3) is kvcore.PackedKV and r3.P == 3 * BS - 1024 and r3.T == 1024
          and bool(mx.array_equal(r3.tk[..., :1024, :], want_t)) and bool(mx.array_equal(r3.pk[..., :r3.P, :], live.pk[..., :r3.P, :])))

    grow(r3, 1500)                                             # the decoded rows are packed: their old records, not a second encode
    check(f"{prof}: decoded tail rows keep their records when packed", r3.ns == 0 and r3.P >= 3 * BS
          and bool(mx.array_equal(r3.pk[..., :3 * BS, :], live.pk[..., :3 * BS, :])) and bool(mx.array_equal(r3.pv[..., :3 * BS, :], live.pv[..., :3 * BS, :])))
    r3 = restore(b2[:3], kc, vc)
    grow(r3, 300)
    b3 = cut(r3)                                               # ... and when written again before they are packed
    rec, exact = kvdisk.parse(b3[-1][0], kc.nbytes)
    check(f"{prof}: decoded tail rows are written as their records, and only exact rows ride along", r3.T - r3.ns == 300 and exact.shape[2] == 300
          and bool(mx.array_equal(b3[2][0], b2[2][0])) and bool(mx.array_equal(exact, r3.tk[..., r3.ns:r3.T, :])), f"P {r3.P} T {r3.T} ns {r3.ns}")
    r3b = restore(b3, kc, vc)
    fa, fb, nr = r3.fetch(), r3b.fetch(), r3.P + r3.ns          # the split between records and tail may differ; the content may not
    check(f"{prof}: such a store restores to the same content and records", r3b.P + r3b.ns == nr and r3b.T - r3b.ns == 300
          and bool(mx.array_equal(fa[0], fb[0]) & mx.array_equal(fa[1], fb[1]))
          and bool(mx.array_equal(r3b.pk[..., :nr, :], r3.pk[..., :nr, :]) & mx.array_equal(r3b.pv[..., :nr, :], r3.pv[..., :nr, :])),
          f"P {r3b.P} T {r3b.T} ns {r3b.ns}")
    t0, n0 = r3.T, r3.ns
    r3.trim(400)
    check(f"{prof}: a trim into the decoded rows", r3.T == t0 - 400 and r3.ns == min(n0, t0 - 400) and r3.offset == 3 * BS + 300 - 400, f"T {r3.T} ns {r3.ns}")

    # a store that ends before the cache does (a shared prefix), inside the tail and before it
    e = S1 + 2648 - 500
    b4 = cut(live, end=e)
    rec, exact = kvdisk.parse(b4[-1][0], kc.nbytes)
    r4 = restore(b4, kc, vc)
    check(f"{prof}: a store ending inside the tail carries the exact rows up to its end", exact.shape[2] == e - live.P and r4.offset == e and r4.T == 1024
          and bool(mx.array_equal(r4.tk[..., 1024 - exact.shape[2]:1024, :], live.tk[..., :exact.shape[2], :]))
          and bool(mx.array_equal(r4.tk[..., :1024 - exact.shape[2], :], kc.decode(live.pk[..., e - 1024:live.P, :]))))
    b5 = cut(live, end=5000)
    check(f"{prof}: a store ending before the tail is records only", [str(k.dtype).split(".")[-1] for k, _ in b5] == ["uint8"] * 3 and b5[-1][0].shape[2] == 5000 - 2 * BS)

kc, vc = kvcore.profile("fit4")

# exact blocks written while the request was dense, then packed ones: what a growing conversation leaves on disk
live = kvcore.PackedKV(kc, vc, pack_min=4096, tail=1024, block=256, mirror=False)
k0, v0 = rand(3000), rand(3000)
KVCache.update_and_fetch(live, k0, v0)
dense_blocks = [(k0[:, :, :BS, :], v0[:, :, :BS, :])]                 # stored at 3,000 rows: one full exact block
k1, v1 = rand(1500), rand(1500)
KVCache.update_and_fetch(live, k1, v1)                                # 4,500 rows: over pack_min, packed on the next append
live._to_packed()
grow(live, 2700)
blocks = dense_blocks + cut(live, start=BS)
r = restore(blocks, kc, vc)
check("exact blocks followed by packed ones restore the live cache", same(r, live), f"P {live.P} T {live.T}")
r = restore(dense_blocks + [(k0[:, :, BS:3000, :], v0[:, :, BS:3000, :])], kc, vc, pack_min=2500)
check("exact blocks alone, over pack_min: packed with an exact tail", type(r) is kvcore.PackedKV and r.P == 3000 - 1024
      and bool(mx.array_equal(r.tk[..., :1024, :], k0[:, :, 3000 - 1024:, :])) and bool(mx.array_equal(r.pk[..., :r.P, :], kc.encode(k0[:, :, :r.P, :]))))

# under pack_min a restore of packed blocks is a plain KVCache of the decoded rows
live = kvcore.PackedKV(kc, vc, pack_min=4096, tail=1024, block=256, mirror=False)
grow(live, 8192, step=2048)
grow(live, 300)
b = cut(live)
small = restore(b[:1], kc, vc, pack_min=32768)
check("under pack_min: a plain KVCache of the decoded rows", type(small) is KVCache and small.offset == BS
      and bool(mx.array_equal(small.keys, kc.decode(live.pk[..., :BS, :]))))
full = restore(b, kc, vc, pack_min=32768)
kf, vf = live.fetch()
check("under pack_min at the stored end: decoded records and the exact tail", type(full) is KVCache and bool(mx.array_equal(full.keys, kf) & mx.array_equal(full.values, vf)))

# hold: the prompt's last rows stay exact through a reply, so a block cut after the reply restores the prompt exactly
K, V = rand(14000), rand(14000)


def feed(kv, a, b, step):
    for i in range(a, b, step):
        j = min(i + step, b)
        k, v = K[:, :, i:j, :], V[:, :, i:j, :]
        if kv.packed or kv.offset + (j - i) >= kv.pack_min:
            kv.append(k, v) if kv.packed else (KVCache.update_and_fetch(kv, k, v), kv._to_packed())
        else:
            KVCache.update_and_fetch(kv, k, v)


A = 8192 + 300                                            # the prompt: 8,492 rows, prefilled in chunks
live = kvcore.PackedKV(kc, vc, pack_min=4096, tail=1024, block=256, mirror=False, hold=4096)
feed(live, 0, A, 2048)
feed(live, A, A + 900, 3)                                 # a reply of 900 rows in verify-sized appends
check("hold: nothing the prompt ended with is packed during the reply", live.P == A - 1024 and live.T == 1024 + 900 and live.anchor == A,
      f"P {live.P} T {live.T} anchor {live.anchor}")
b = cut(live, end=A)
r = restore(b, kc, vc)
r.hold = 4096
ref = kvcore.PackedKV(kc, vc, pack_min=4096, tail=1024, block=256, mirror=False, hold=4096)
feed(ref, 0, A, 2048)
feed(ref, A, A + 3, 3)
feed(r, A, A + 3, 3)
check("hold: a block cut after the reply restores the prompt's cache exactly", same(r, ref), f"P {r.P} T {r.T}")
feed(live, A + 900, A + 4096 + 700, 3)                    # a reply longer than the hold
left = kvdisk.parse(cut(live, end=A)[-1][0], kc.nbytes)[1].shape[2] if live.P < A else 0
check("hold: past it a window of tail + hold rows stays exact", live.T <= 1024 + 4096 + 256 + 3 and live.P > A - 1024,
      f"T {live.T}; exact rows left before the prompt's end: {left}")
plain = kvcore.PackedKV(kc, vc, pack_min=4096, tail=1024, block=256, mirror=False)
feed(plain, 0, A, 2048)
feed(plain, A, A + 900, 3)
check("without hold the tail stays at its size", plain.T < 1024 + 256 + 3 and plain.P > A - 1024)

# the restored cache works: appends, a pack event, trim
live = kvcore.PackedKV(kc, vc, pack_min=4096, tail=1024, block=256, mirror=False)
grow(live, 8192, step=2048)
grow(live, 300)
b = cut(live)
r = restore(b, kc, vc)
grow(r, 700)
grow(live, 0)
check("a restored cache appends and packs", r.offset == live.offset + 700 and r.P > live.P and r.T >= 1024)
check("and trims", r.trim(650) == 650 and r.offset == live.offset + 50)
try:
    kvdisk.parse(b[-1][0], 132)
    check("a container of another codec is refused", False)
except ValueError:
    check("a container of another codec is refused", True)
print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
