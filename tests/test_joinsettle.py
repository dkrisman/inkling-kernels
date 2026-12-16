#!/usr/bin/env python3
"""joinsettle (INKLING_JOIN_SETTLE, word `room`): the window states of a batch written once, into a buffer with
room, when a row leaves or joins. No model: oMLX's own window-state code on the CPU, random keys.

- `plan`: every row keeps its distance to the newest key; common left padding and a common tail are dropped; the
  capacity holds the keys and one more window, rounded up;
- filter, extend, merge and extract give the rows oMLX's own methods give: for random batches with ragged ends and
  rows longer than the window, each row's keys, values and conv windows are equal, right after the operation and
  after further decode steps with ragged trims on both;
- the state written has room: the next append allocates nothing new (the buffer object is the same);
- a row cut out of a ragged state leaves the other rows where they are (oMLX's extract realigns them all);
- an oMLX whose window-buffer code reads differently leaves the word off;
- word `keep`: a batch that rows join and leave in turn gives the rows oMLX's methods give while the retired
  buffers are written again in place; an array read elsewhere keeps its contents; a buffer whose array is the
  state's published slot is not kept; the kept bytes stay under the limit, the batch's end drops them, and another
  thread does not get them.

  $OMLX_PY -I tests/test_joinsettle.py
"""
import random
import sys
from pathlib import Path

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/omlx_hook"]
import os  # noqa: E402

os.environ["INKLING_JOIN_SETTLE"] = "room"
os.environ["INKLING_JOIN_SETTLE_QUANT"] = "16"
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
from mlx_lm.models.cache import ArraysCache as Plain  # noqa: E402
from omlx.patches.inkling2 import cache as C  # noqa: E402

import joinsettle  # noqa: E402

Base = C.ArraysCache
STOCK = {"filter": Base.filter, "extend": Base.extend, "extract": Base.extract, "merge": Base.__dict__["merge"]}
PASSED = FAILED = 0
H, D = 2, 4


def check(name, ok, note=""):
    global PASSED, FAILED
    if ok:
        PASSED += 1
    else:
        FAILED += 1
        print(f"FAIL {name} {note}")


def keys_for(rng, rows, length):
    """Keys and values every element of which says where it came from (exact in float32)."""
    k = mx.array([[[[rng.randrange(1 << 20)] * D] * length] * H for _ in range(rows)], dtype=mx.float32)
    k = k + mx.arange(length, dtype=mx.float32)[None, None, :, None]
    return k, k + 0.5


def single(rng, window, length):
    state = Base(window=window)
    for slot in range(C.CONV, C.CONV + 4):
        state.cache[slot] = mx.array([[rng.randrange(1000) for _ in range(3)]], dtype=mx.float32)
    done = 0
    while done < length:                                # a prefill in chunks, then the state as oMLX stores it
        step = min(length - done, rng.choice([1, 5, 16, 40]))
        C.append(state, *keys_for(rng, 1, step))
        done += step
    return state


def steps(rng, state, n, ragged=True):
    """Decode steps on a batch state: a block of three keys per row, then each row drops 0-3 of them."""
    for _ in range(n):
        rows = state.cache[C.KEYS].shape[0]
        C.append(state, *keys_for(rng, rows, 3))
        counts = [rng.randrange(0, 3) for _ in range(rows)] if ragged else [1] * rows
        assert C.trim(state, counts)


def batch(seed, window, lengths, cycles):
    rng = random.Random(seed)
    state = STOCK["merge"].__get__(None, Base)([single(rng, window, n) for n in lengths])
    steps(rng, state, cycles)
    return state


def row_lists(row):
    return [None if c is None else c.tolist() for c in row.cache]


def rows_of(state):
    """Each row as oMLX's own extract returns it: keys, values, conv windows."""
    return [row_lists(STOCK["extract"](state, i)) for i in range(state.cache[C.KEYS].shape[0])]


def same_row(ra, rb, window):
    """Two rows hold the same state: the conv windows are equal and so are the keys and values, newest first, for as
    many as both hold; each holds every key the next token can reach (window - 1) or all it ever had. (oMLX keeps
    up to a tile of older keys more or fewer depending on where its buffer was last cut; no step reads them.)"""
    if ra[C.CONV:] != rb[C.CONV:]:
        return False
    for slot in (C.KEYS, C.VALUES):
        for ha, hb in zip(ra[slot][0], rb[slot][0]):                 # per head: [keys][dim]
            m = min(len(ha), len(hb))
            if m < min(window - 1, max(len(ha), len(hb))) or ha[len(ha) - m:] != hb[len(hb) - m:]:
                return False
    return True


def same(a, b):
    ra, rb = rows_of(a), rows_of(b)
    return len(ra) == len(rb) and all(same_row(x, y, a.window) for x, y in zip(ra, rb))


def test_plan():
    # one source, rows 0 and 2 kept: common padding 3 and common tail 1 go
    got = joinsettle.plan([(16, 80, [5, 3], [1, 2])], window=32, quant=16)
    check("plan: keys", got[0] == 80 - 16 - 3 - 1, got)
    check("plan: capacity holds one more window, rounded up", got[1] == 104 and got[1] >= got[0] + 32, got)
    # a window that is just full (window - 1 keys and up to a tile and a ragged end more) stays in one size
    sizes = {joinsettle.plan([(0, n, [0], [0])], window=1024, quant=256)[1] for n in range(1023, 1060)}
    check("plan: a full window has one capacity", len(sizes) == 1 and min(sizes) >= 1059 + 1024, sizes)
    check("plan: pads and tails", got[2] == [2, 0] and got[3] == [0, 1], got)
    check("plan: one move", got[4] == [(19, 79, 0)], got)
    # two sources of different widths: the shorter one is right-aligned
    got = joinsettle.plan([(0, 50, [0, 0], [0, 2]), (0, 20, [0], [0])], window=32, quant=16)
    check("plan: join", got[0] == 50 and got[2] == [0, 0, 30] and got[3] == [0, 2, 0] and got[4] == [(0, 50, 0), (0, 20, 30)], got)
    # the joining row is the longer one: the batch's rows are padded
    got = joinsettle.plan([(0, 20, [0, 4], [1, 0]), (0, 50, [0], [0])], window=32, quant=16)
    check("plan: a longer row joins", got[0] == 50 and got[2] == [30, 34, 0] and got[4] == [(0, 20, 30), (0, 50, 0)], got)
    check("plan: nothing left", joinsettle.plan([(0, 4, [4], [0])], window=32, quant=16) is None)


def test_equal():
    rng = random.Random(7)
    counts = {"filter": 0, "extend": 0, "merge": 0, "extract": 0}
    for trial in range(120):
        window = rng.choice([32, 64])
        lengths = [rng.randrange(1, 150) for _ in range(rng.randrange(2, 7))]
        cycles = rng.randrange(0, 6)
        seed = 1000 + trial
        # filter
        keep = rng.sample(range(len(lengths)), rng.randrange(1, len(lengths)))
        if rng.random() < 0.5:
            keep.sort()
        a, b = batch(seed, window, lengths, cycles), batch(seed, window, lengths, cycles)
        STOCK["filter"](a, keep)
        before = joinsettle.STATS["window states written with room"]
        b.filter(keep)
        if joinsettle.STATS["window states written with room"] > before:
            counts["filter"] += 1
            buf = b.__dict__["_omlx_window"]
            check("filter: room for a window of keys", buf.capacity >= buf.n + window, (buf.capacity, buf.n))
        ok = same(a, b)
        check("filter: rows as oMLX's", ok, (trial, window, lengths, cycles, keep))
        ra, rb = random.Random(seed + 1), random.Random(seed + 1)
        steps(ra, a, 3)
        buf = b.__dict__["_omlx_window"]
        steps(rb, b, 3)
        check("filter: decode steps after it", same(a, b), (trial, keep))
        check("filter: the steps after it wrote into the same buffer", b.__dict__["_omlx_window"] is buf)
        # extend: a batch or a single row joins
        other = [rng.randrange(1, 150) for _ in range(rng.choice([1, 1, 1, 3]))]
        a, b = batch(seed, window, lengths, cycles), batch(seed, window, lengths, cycles)
        oa, ob = batch(seed + 5, window, other, 0), batch(seed + 5, window, other, 0)   # a joining state is not ragged
        STOCK["extend"](a, oa)
        before = joinsettle.STATS["window states written with room"]
        b.extend(ob)
        counts["extend"] += joinsettle.STATS["window states written with room"] > before
        check("extend: rows as oMLX's", same(a, b), (trial, window, lengths, other, cycles))
        ra, rb = random.Random(seed + 2), random.Random(seed + 2)
        steps(ra, a, 3)
        steps(rb, b, 3)
        check("extend: decode steps after it", same(a, b), trial)
        # merge of single rows
        ra, rb = random.Random(seed + 3), random.Random(seed + 3)
        sa, sb = [single(ra, window, n) for n in lengths], [single(rb, window, n) for n in lengths]
        a = STOCK["merge"].__get__(None, Base)(sa)
        before = joinsettle.STATS["window states written with room"]
        b = Base.merge(sb)
        counts["merge"] += joinsettle.STATS["window states written with room"] > before
        check("merge: rows as oMLX's", same(a, b), (trial, lengths))
        steps(ra, a, 3)
        steps(rb, b, 3)
        check("merge: decode steps after it", same(a, b), trial)
        # extract from a ragged state
        a, b = batch(seed, window, lengths, cycles), batch(seed, window, lengths, cycles)
        i = rng.randrange(len(lengths))
        before = joinsettle.STATS["rows cut out"]
        row_a, row_b = STOCK["extract"](a, i), b.extract(i)
        cut = joinsettle.STATS["rows cut out"] > before
        counts["extract"] += cut
        check("extract: the row as oMLX's", row_lists(row_a) == row_lists(row_b), (trial, i))
        if cut:
            check("extract: the other rows stay ragged", C.tails(b) is not None)
        check("extract: the state's rows as before", same(a, b), trial)
    for kind, n in counts.items():
        check(f"{kind}: taken by the module in most trials", n >= 60, n)


def test_fallbacks():
    rng = random.Random(3)
    # a ragged state that joins: oMLX's own extend, whatever it does with it
    a, other = batch(5, 32, [40, 9], 3), batch(6, 32, [20, 30], 3)
    if C.tails(other) is not None:
        before = joinsettle.STATS["window states written with room"]
        a.extend(other)
        check("a ragged joining state is oMLX's", joinsettle.STATS["window states written with room"] == before)
    # a state without keys, a plain mlx-lm state, a full-attention layer's conv state: oMLX's own methods
    empty = Base(window=32)
    empty.cache[C.CONV] = mx.zeros((2, 3))
    before = joinsettle.STATS["window states written with room"]
    empty.filter([1])
    check("a state without keys is oMLX's", joinsettle.STATS["window states written with room"] == before and empty.cache[C.CONV].shape[0] == 1)
    plain = Plain(4)
    plain.cache[0] = mx.zeros((3, 2))
    plain.filter([0, 2])
    check("mlx-lm's own class is untouched", plain.cache[0].shape[0] == 2)
    # another oMLX: the word stays off
    known = set(joinsettle.ROOM_KNOWN)
    joinsettle.ROOM_KNOWN.clear()
    try:
        try:
            joinsettle.install_room(mx)
            check("another window-buffer text is refused", False)
        except RuntimeError as exc:
            check("another window-buffer text is refused", "not the text" in str(exc), exc)
    finally:
        joinsettle.ROOM_KNOWN.update(known)
    del rng


def kept_arrays():
    return [a for pairs in joinsettle.KEPT.values() for pair in pairs for a in pair]


def test_keep():
    import threading

    joinsettle.ON.add("keep")
    stats = joinsettle.STATS
    try:
        for trial in range(12):
            rng = random.Random(500 + trial)
            window = rng.choice([32, 64])
            lengths = [rng.randrange(window + 20, 200) for _ in range(rng.randrange(3, 6))]
            a, b = batch(900 + trial, window, lengths, 2), batch(900 + trial, window, lengths, 2)
            reused0, serial = stats["window states written into a kept buffer"], 0
            for op in range(14):
                rows = a.cache[C.KEYS].shape[0]
                held = b.cache[C.KEYS]                       # a slot someone still reads: it must keep its contents
                held_was = held.tolist()
                if op % 2 == 0 and rows > 1:
                    keep = sorted(rng.sample(range(rows), rows - 1))
                    STOCK["filter"](a, keep)
                    b.filter(keep)
                    kind = "leave"
                else:
                    serial += 1
                    n = rng.randrange(window + 20, 200) if rng.random() < 0.7 else rng.randrange(1, window)
                    oa, ob = batch(7000 + 50 * trial + serial, window, [n], 0), batch(7000 + 50 * trial + serial, window, [n], 0)
                    STOCK["extend"](a, oa)
                    b.extend(ob)
                    kind = "join"
                check(f"keep: rows as oMLX's after a {kind}", same(a, b), (trial, op))
                check("keep: an array read elsewhere keeps its contents", held.tolist() == held_was, (trial, op))
                ra, rb = random.Random(31 * trial + op), random.Random(31 * trial + op)
                steps(ra, a, 2)
                steps(rb, b, 2)
                check(f"keep: decode steps after a {kind}", same(a, b), (trial, op))
                check("keep: under the limit", joinsettle.KEPT_BYTES[0] <= joinsettle.KEEP
                      and joinsettle.KEPT_BYTES[0] == sum(int(x.nbytes) for x in kept_arrays()))
                check("keep: no kept array is a state's buffer or slot",
                      not any(x is y for x in kept_arrays()
                              for y in (b.__dict__["_omlx_window"].keys, b.__dict__["_omlx_window"].values, b.cache[C.KEYS], b.cache[C.VALUES])))
            check("keep: retired buffers were written again", stats["window states written into a kept buffer"] - reused0 >= 3,
                  (trial, stats["window states written into a kept buffer"] - reused0))
        # a state as oMLX's own filter leaves it: its buffer's array is the published slot, and is not kept
        joinsettle.keep_drop()
        b = batch(41, 32, [90, 120, 150], 0)
        STOCK["filter"](b, [0, 1, 2])
        slot = b.cache[C.KEYS]
        b.filter([0, 2])
        check("keep: a published slot is not kept", not any(x is slot for x in kept_arrays()))
        # the limit: the least recently used shape goes first
        limit, joinsettle.KEEP = joinsettle.KEEP, 2 << 20
        try:
            joinsettle.keep_drop()
            for rows in (2, 3, 4, 5):
                k = mx.zeros((rows, H, 4096, D), dtype=mx.float32)           # 128 KB a row, twice: 0.5, 0.75, 1 and 1.25 MB
                joinsettle.keep_put(k, mx.zeros((rows, H, 4096, D), dtype=mx.float32))
            shapes = [key[1][0] for key in joinsettle.KEPT]
            check("keep: the limit drops the oldest shapes", joinsettle.KEPT_BYTES[0] <= 2 << 20 and shapes == [5], shapes)
            got = []
            t = threading.Thread(target=lambda: got.append(joinsettle.keep_take((5, H, 4096, D), (5, H, 4096, D), mx.float32, mx.float32)))
            t.start()
            t.join()
            check("keep: another thread gets nothing", got == [None])
            check("keep: the thread that kept it gets it", joinsettle.keep_take((5, H, 4096, D), (5, H, 4096, D), mx.float32, mx.float32) is not None
                  and joinsettle.KEPT_BYTES[0] == 0 and not joinsettle.KEPT)
            joinsettle.keep_put(mx.zeros((2, H, 64, D)), mx.zeros((2, H, 64, D)))
            joinsettle.keep_put(mx.zeros((3, H, 64, D)), mx.zeros((3, H, 64, D)))
            import time
            joinsettle.KEPT_AT[next(iter(joinsettle.KEPT))] -= joinsettle.KEEP_S + 1
            joinsettle.keep_expire(time.monotonic())
            check("keep: a shape not used lately is dropped", [key[1][0] for key in joinsettle.KEPT] == [3]
                  and joinsettle.KEPT_BYTES[0] == sum(int(x.nbytes) for x in kept_arrays()), list(joinsettle.KEPT))
            joinsettle.KEEP_OK[0] = lambda: False
            check("keep: nothing is kept when memory does not allow it",
                  not joinsettle.keep_put(mx.zeros((4, H, 64, D)), mx.zeros((4, H, 64, D))) and not joinsettle.KEPT)
        finally:
            joinsettle.KEEP, joinsettle.KEEP_OK[0] = limit, None
            joinsettle.keep_drop()
    finally:
        joinsettle.ON.discard("keep")


joinsettle.install_room(mx)
test_plan()
test_equal()
test_fallbacks()
test_keep()
print(f"{PASSED} passed, {FAILED} failed")
sys.exit(1 if FAILED else 0)
