#!/usr/bin/env python3
"""winapart (INKLING_WIN_APART; parked in experiments/): a batch's sliding-window states stay per request until a
forward reads them.
Small arrays on the CPU device, oMLX's own state class:

- a merge of single-row states and an extend with one hold the rows by reference; nothing is copied;
- extract hands back the row itself, filter and extend edit the list, the batch size follows;
- the first read of the slots gives exactly what oMLX's own merge / extend / filter give for the same rows
  (keys, values, conv windows, padding), and the object is an ordinary state from then on: appending to it
  and extracting from it match oMLX's;
- an extend of a batch a forward has joined keeps that joined state as one piece beside the new row: the new row
  comes back as it is, a row of the joined piece is cut out as oMLX cuts it, and joined it equals oMLX's extend;
- oMLX's evaluation of a layer after a join evaluates the pieces and joins nothing;
- a merge with a joined state of several rows is left to oMLX; so are empty states and a merge of one row;
- inside oMLX's batch reconcile a single-row state's extract(0) is the state itself, outside it a copy.

  $OMLX_PY -I tests/test_winapart.py
"""
import sys
from pathlib import Path

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments"]
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
from omlx.patches.inkling2 import cache as C  # noqa: E402

bad = total = 0


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


HEADS, DIM, WINDOW = 2, 4, 48


def row(seed, n):
    """A single-request sliding state after n tokens of prefill in two chunks, as the model fills it."""
    mx.random.seed(seed)
    s = C.ArraysCache(C.SLOTS, window=WINDOW)
    for part in (n // 2, n - n // 2):
        C.append(s, mx.random.normal((1, HEADS, part, DIM)), mx.random.normal((1, HEADS, part, DIM)))
    for slot in range(C.CONV, C.PADDING):
        s.cache[slot] = mx.random.normal((1, 3, 5))
    return s


def same(a, b):
    if len(a.cache) != len(b.cache):
        return False
    for x, y in zip(a.cache, b.cache):
        if (x is None) != (y is None):
            return False
        if x is not None and (x.shape != y.shape or not bool(mx.all(x == y).item())):
            return False
    return True


Base = C.ArraysCache
stock = {n: Base.__dict__[n] for n in ("merge", "extend", "extract", "filter")}
sizes = (70, 33, 120, 64)

# what oMLX gives for the same rows, before the module is loaded
ref_merge = Base.merge([row(i, n) for i, n in enumerate(sizes)])
ref_extend = row(0, sizes[0])
ref_extend.extend(row(1, sizes[1]))
ref_extend.extend(row(2, sizes[2]))
ref_filter = Base.merge([row(i, n) for i, n in enumerate(sizes)])
ref_filter.filter([0, 2, 3])
ref_rows = [Base.merge([row(i, n) for i, n in enumerate(sizes)]).extract(k) for k in range(4)]
mx.eval([c for s in (ref_merge, ref_extend, ref_filter, *ref_rows) for c in s.cache if c is not None])

import winapart  # noqa: E402

winapart.activate()
try:
    rows = [row(i, n) for i, n in enumerate(sizes)]
    m = Base.merge(rows)
    check("a merge of single-row states holds them by reference", type(m) is winapart.Apart and m.__dict__["_rows"] == rows)
    check("the class keeps oMLX's name", type(m).__name__ == "ArraysCache" and isinstance(m, Base))
    check("batch size without a join", m.batch_size == 4 and winapart.STATS["joined"] == 0)
    check("extract hands back the row itself", m.extract(2) is rows[2] and winapart.STATS["joined"] == 0)
    check("not empty, bytes counted, no join", (not m.empty()) and m.nbytes == sum(r.nbytes for r in rows) and winapart.STATS["joined"] == 0)
    check("tails and realign leave it apart", C.tails(m) is None and (C.realign(m) or True) and type(m) is winapart.Apart)
    joined_before = winapart.STATS["joined"]
    got = m.cache
    check("the first read joins once and the object is an ordinary state", type(m) is Base and winapart.STATS["joined"] == joined_before + 1
          and got is m.cache)
    check("joined slots equal oMLX's merge", same(m, ref_merge))
    k1, v1 = mx.random.normal((4, HEADS, 1, DIM)), mx.random.normal((4, HEADS, 1, DIM))
    a = C.append(m, k1, v1)
    b = C.append(ref_merge, k1, v1)
    check("appending to it matches appending to oMLX's merge", same(m, ref_merge) and bool(mx.all(a[0] == b[0]).item())
          and bool(mx.all(a[1] == b[1]).item()))

    e = row(0, sizes[0])
    e_id, r1, r2 = id(e), row(1, sizes[1]), row(2, sizes[2])
    e.extend(r1)
    check("an extend of a single-row state keeps the object and holds both rows", id(e) == e_id and type(e) is winapart.Apart
          and e.batch_size == 2 and e.extract(1) is r1 and type(e.extract(0)) is Base)
    own = e.extract(0)
    check("its own row took the slots and the growth buffer along", own.cache[C.KEYS] is not None and "_omlx_window" in own.__dict__
          and own.window == WINDOW)
    e.extend(r2)
    check("a second extend appends", e.batch_size == 3 and e.extract(2) is r2 and winapart.STATS["joined"] == joined_before + 1)
    check("joined after two extends equals oMLX's two extends", same(e, ref_extend))

    f = Base.merge([row(i, n) for i, n in enumerate(sizes)])
    keep_rows = [f.extract(i) for i in (0, 2, 3)]
    f.filter([0, 2, 3])
    check("filter edits the list", type(f) is winapart.Apart and f.batch_size == 3 and [f.extract(i) for i in range(3)] == keep_rows)
    f2 = Base.merge([row(i, n) for i, n in enumerate(sizes)])
    f2.filter(mx.array([0, 2, 3]))
    check("filter takes an index array", f2.batch_size == 3)
    # oMLX filters the joined state: the kept rows keep their columns. Row by row the keys must agree.
    ok = True
    for k, src in enumerate((0, 2, 3)):
        x = f.extract(k)
        y = ref_rows[src]
        ok = ok and bool(mx.all(x.cache[C.KEYS] == y.cache[C.KEYS]).item()) and bool(mx.all(x.cache[C.CONV] == y.cache[C.CONV]).item())
    check("rows after a filter equal the rows oMLX extracts", ok)
    f.filter([])
    check("a filter to nothing leaves an empty batch", f.batch_size == 0 and f.empty())

    # a batch a forward has joined, extended with a row: the joined state is one piece, the row another
    def joined3():
        j = stock["merge"].__get__(None, Base)([row(i, n) for i, n in enumerate(sizes[:3])])
        k, v = mx.random.normal((3, HEADS, 1, DIM)), mx.random.normal((3, HEADS, 1, DIM))
        C.append(j, k, v)                           # as a forward leaves it
        return j, (k, v)

    mx.random.seed(77)
    ref_j, _ = joined3()
    stock["extend"](ref_j, row(3, sizes[3]))
    ref_j_rows = [stock["extract"](ref_j, i) for i in range(4)]
    ref_j_f = stock["merge"].__get__(None, Base)([stock["extract"](ref_j, i) for i in range(4)])
    stock["filter"](ref_j_f, mx.array([1, 3]))
    mx.random.seed(77)
    j, _ = joined3()
    j_id, new_row, before = id(j), row(3, sizes[3]), winapart.STATS["joined"]
    j.extend(new_row)
    check("an extend of a joined batch keeps it as one piece beside the new row", id(j) == j_id and type(j) is winapart.Apart
          and j.batch_size == 4 and [p.batch_size for p in j.__dict__["_rows"]] == [3, 1] and winapart.STATS["joined"] == before)
    check("... the new row comes back as it is", j.extract(3) is new_row)
    got_rows = [j.extract(i) for i in range(4)]
    check("... a row of the joined piece is cut out as oMLX cuts it", all(same(a, b) for a, b in zip(got_rows, ref_j_rows))
          and winapart.STATS["joined"] == before and type(j) is winapart.Apart)
    jf, _unused = None, None
    mx.random.seed(77)
    jf, _ = joined3()
    jf.extend(row(3, sizes[3]))
    jf.filter([1, 3])
    check("... a filter cuts the joined piece and keeps the row", type(jf) is winapart.Apart and jf.batch_size == 2
          and [p.batch_size for p in jf.__dict__["_rows"]] == [1, 1] and winapart.STATS["joined"] == before)
    check("... rows after that filter equal oMLX's", all(
        bool(mx.all(jf.extract(k).cache[C.KEYS] == ref_j_rows[src].cache[C.KEYS]).item())
        and bool(mx.all(jf.extract(k).cache[C.CONV] == ref_j_rows[src].cache[C.CONV]).item()) for k, src in enumerate((1, 3))))
    _ = j.cache
    check("... joined, it equals oMLX's extend of the joined batch", type(j) is Base and same(j, ref_j))
    mx.random.seed(77)
    jr, _ = joined3()
    jr.extend(row(3, sizes[3]))
    jr.filter([2, 0])
    check("... a reordering filter joins and is oMLX's", type(jr) is Base and jr.batch_size == 2)

    class Sch:                                       # a stand-in for omlx.scheduler's three names
        calls = []
        _RESTORE_POOL_FLUSH_BYTES = 1

        class BlockAwarePrefixCache:
            @staticmethod
            def _flush_restore_pool_if_over(n):
                Sch.calls.append(("pool", n))

        @staticmethod
        def _eval_cache_layer(layer):
            Sch.calls.append(("stock", layer))

    winapart._hook_eval(Sch)
    held = Base.merge([row(1, 30), row(2, 31)])
    plain = stock["merge"].__get__(None, Base)([row(1, 30), row(2, 31)])
    before = winapart.STATS["joined"]
    Sch._eval_cache_layer(held)
    Sch._eval_cache_layer(plain)
    check("oMLX's evaluation after a join leaves a batch held apart apart", type(held) is winapart.Apart
          and winapart.STATS["joined"] == before and Sch.calls == [("pool", 1), ("stock", plain)])

    g = Base.merge([row(i, n) for i, n in enumerate(sizes[:2])])
    big = stock["merge"].__get__(None, Base)([row(5, 40), row(6, 90)])
    g.extend(big)
    check("an extend with a joined state of several rows joins and goes on as oMLX does", type(g) is Base and g.batch_size == 4)
    one = Base.merge([row(7, 50)])
    check("a merge of one row is oMLX's", type(one) is Base)
    two = Base.merge([big, row(8, 20)])
    check("a merge with a joined state is oMLX's", type(two) is Base and two.batch_size == 3)
    empties = Base.merge([Base(C.SLOTS, window=WINDOW), Base(C.SLOTS, window=WINDOW)])
    check("empty states are left to oMLX", type(empties) is Base)

    nested = Base.merge([Base.merge([row(1, 30), row(2, 31)]), row(3, 32)])
    check("a merge that includes a batch held apart flattens it", type(nested) is winapart.Apart and nested.batch_size == 3)

    s = row(9, 77)
    c = s.extract(0)
    check("outside a reconcile extract(0) is a copy", c is not s and bool(mx.all(c.cache[C.KEYS] == s.cache[C.KEYS]).item()))
    winapart._SCOPE.reconcile = 1
    try:
        check("inside a reconcile a single-row state's extract(0) is the state", s.extract(0) is s)
        wide = stock["merge"].__get__(None, Base)([row(5, 40), row(6, 90)])
        check("... a row of a joined state is still cut out", wide.extract(0) is not wide and wide.extract(0).batch_size == 1)
    finally:
        winapart._SCOPE.reconcile = 0

    p = Base.merge([row(1, 30), row(2, 31)])
    p.prepare(lengths=[3, 4])
    _ = p.cache
    check("lengths set before the join survive it", p.lengths is not None and p.lengths.tolist() == [3, 4])
finally:
    Base.merge, Base.extend, Base.extract, Base.filter = (classmethod(stock["merge"].__func__), stock["extend"], stock["extract"],
                                                         stock["filter"])

print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
