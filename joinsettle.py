"""INKLING_JOIN_SETTLE=1 (default off): a request that joins a decoding batch or leaves it costs the other requests
one allocation of the batch's sliding-window states instead of three, from MLX's buffer pool where it can.

What it costs without this (Inkling 2 Mini, 13 requests of 570 tokens: 80 arrays, 1.2 GB): every one of
the 40 sliding layer visits keeps its key window as one array per batch, [rows, heads, keys, dim], in a buffer with
room to grow. When a row leaves, oMLX first moves every row's ragged end back into line (a new buffer), then gathers
the rows that stay (another, without room), and the next decode step, finding no room, cuts a third; a join does the
same with a concatenation in the middle. No two of these buffers have a size MLX's pool holds (the size changes
with the row count and with every token of context), so each is fresh memory from the system, 17 ms per GB against
2.5 ms for the copy itself; and oMLX clears the pool after every layer once it holds more than 4 GB, which on a
busy server is always. Measured beside 8-13 requests: 92 ms for the filter and 42 ms more in the cycle after it,
52 ms for a join's extend and 20-40 ms more in the cycle after it; every running request waits through them.

Words (INKLING_JOIN_SETTLE=1 is all four):
  room   the window states are written once, straight into a buffer with room for the next INKLING window of keys,
         its length rounded up to INKLING_JOIN_SETTLE_QUANT keys (default 256) so that the size comes back and the
         pool can serve it. Rows keep their ragged ends (the buffer's `tails`), as they do between two decode steps;
         a row handed out (`extract`) is cut from the buffer without moving the others. The rows hold what oMLX's
         own filter, extend, merge and extract leave: the same keys in the same order, the same padding.
  pool   oMLX's flush of the buffer pool (after every layer of a join, a filter and a prompt-cache restore, when
         the pool holds more than 4 GB) waits until the pool holds INKLING_JOIN_SETTLE_POOL_MB (default 16384); at
         a join or a leaving row it is looked at once, at the end. A restore runs before every join of a request
         with a cached prefix, so without this the buffers the last leaving row freed are gone by then
  clear  oMLX clears the pool eight steps after every request that ends and several times while it admits one
         (around its prefill, at the insert, before a finished request's cache is stored), so the buffers a
         leaving row frees are gone when the next request joins. With the word those clears wait while other
         requests are decoding, the pool is under the same limit and MLX's memory plus that limit is under half of
         oMLX's prefill target (the prefill reserve's clears only for up to 4,096 tokens to prefill). A clear oMLX
         makes because it needs the memory, the one every 1,024 generated tokens (its guard against the system's
         limit on pooled buffers), the periodic one and the one when the batch empties run as before, so the pool is
         still emptied every second or two under load
  once   the layers are evaluated together at the end of the filter or the extend, not one by one, while what the
         operation copies is under INKLING_JOIN_SETTLE_MB (default 4096; above it, layer by layer as oMLX does)

One more, off unless named (INKLING_JOIN_SETTLE=all is all five; it needs `room`):
  keep   the buffers a join or a leaving row retires are kept by this module, up to INKLING_JOIN_SETTLE_KEEP_MB
         (default 8192, the least recently used shape goes first), and the next join or leaving row that needs
         that shape writes into them in place: no allocation and no fill. The pool cannot do this on a busy
         server, because oMLX has to clear it every 1,024 generated tokens (the sampler leaves a small buffer per
         token there, and the system limits their number), which takes the window buffers with it: beside eight
         requests two joins of three found the pool empty. A batch that changes between N and N + 1 requests
         swaps two sets of buffers. Kept buffers are dropped when their shape was not asked for or retired
         again within INKLING_JOIN_SETTLE_KEEP_S seconds (default 30: a batch whose contexts grew has other
         shapes), when the batch empties, when oMLX frees memory because it needs it, and when MLX's memory
         with them is over half of oMLX's prefill target. MLX writes
         in place only into an array nothing else refers to, and copies otherwise, so a buffer still read
         elsewhere is never changed; a buffer whose array is also the state's published slot is not kept

Covered: `GenerationBatch.filter` and `GenerationBatch.extend` (the decoding batch) for `pool` and `once`; the
sliding-window state class of oMLX's Inkling 2 patch for `room`, wherever it is filtered, extended, merged or
extracted. `room` follows oMLX's window buffer field by field; the module checks that code's text at start and
leaves the word off on an oMLX where it differs. Registers with conc (INKLING_CONC).
INKLING_JOIN_SETTLE_LOG=N logs the counters every N joins and leaving rows (default 200).
"""
import logging
import os
import threading
import time

log = logging.getLogger("inkling_kernels")

WORDS = {"room", "pool", "once", "clear", "keep"}
DEFAULT = {"room", "pool", "once", "clear"}
_v = os.environ.get("INKLING_JOIN_SETTLE", "")
ON = set() if _v in ("", "0") else (set(DEFAULT) if _v == "1" else set(WORDS) if _v == "all" else {w for w in _v.split(",") if w})
LIMIT = int(float(os.environ.get("INKLING_JOIN_SETTLE_MB", "4096")) * 2 ** 20)
POOL = int(float(os.environ.get("INKLING_JOIN_SETTLE_POOL_MB", "16384")) * 2 ** 20)
QUANT = max(16, int(os.environ.get("INKLING_JOIN_SETTLE_QUANT", "256")))
KEEP = int(float(os.environ.get("INKLING_JOIN_SETTLE_KEEP_MB", "8192")) * 2 ** 20)
KEEP_S = float(os.environ.get("INKLING_JOIN_SETTLE_KEEP_S", "30"))
SHORT = 4096             # prompt tokens up to which the prefill reserve's clears may wait (the word `clear`)
LOG_EVERY = int(os.environ.get("INKLING_JOIN_SETTLE_LOG", "200"))
DEBUG = os.environ.get("INKLING_JOIN_SETTLE_DEBUG") == "1"     # one log line per join and leaving row: times and the pool
STATS = {"filter": 0, "extend": 0, "layer by layer (over the limit)": 0, "pool cleared": 0, "MB copied, most": 0,
         "window states written with room": 0, "window states as oMLX has them": 0, "rows cut out": 0,
         "clears after a request held back": 0, "clears after a request": 0,
         "window states written into a kept buffer": 0}
EDGE = 64                # capacities step at window + EDGE + k * QUANT keys, so a window that is just full stays in one size
TLS = threading.local()
KEPT = {}                # (thread, keys shape, values shape, dtypes) -> [(keys, values), ...]: retired window buffers, the
KEPT_BYTES = [0]         # least recently used shape first. A buffer is written again only by the thread that retired it
KEPT_AT = {}             # shape -> when it was last retired or asked for
KEEP_OK = [None]         # set by install(): whether memory allows kept buffers (None: no check)
# sha256 (first 16 hex digits) of the window-buffer code `room` follows (omlx/patches/inkling2/cache.py: _Buffer,
# _buffer, _reach, _publish, _padding, _join, realign, tails, trim, append and the ArraysCache class): 0.8.6rc1
ROOM_KNOWN = {"379c7985ad425e86"}
ROOM_NAMES = ("_Buffer", "_buffer", "_reach", "_publish", "_padding", "_join", "realign", "tails", "trim", "append")


def _arrays(tree, out):
    import mlx.core as mx

    if isinstance(tree, mx.array):
        out.append(tree)
    elif isinstance(tree, (list, tuple)):
        for t in tree:
            _arrays(t, out)
    elif isinstance(tree, dict):
        for t in tree.values():
            _arrays(t, out)
    return out


def layer_arrays(layer, out):
    """The arrays a filter or an extend of this layer writes anew. A layer that holds its rows by reference has none."""
    sub = getattr(layer, "caches", None)
    if isinstance(sub, (list, tuple)):
        for c in sub:
            layer_arrays(c, out)
        return out
    if layer is None or type(layer).__name__ == "PackedBatch":
        return out
    try:
        state = layer.state
    except (AttributeError, NotImplementedError):
        return out
    return _arrays(state, out)


def copied_bytes(cache) -> int:
    out = []
    for layer in cache or ():
        layer_arrays(layer, out)
    return sum(int(a.nbytes) for a in out)


def _count(kind):
    STATS[kind] += 1
    n = STATS["filter"] + STATS["extend"]
    if LOG_EVERY and n % LOG_EVERY == 0:
        log.warning("inkling-kernels: join settle: %s", ", ".join(f"{k} {v}" for k, v in STATS.items()))


def room_digest(C):
    import hashlib
    import inspect

    text = "".join(inspect.getsource(getattr(C, n)) for n in ROOM_NAMES) + inspect.getsource(C.ArraysCache)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def keep_drop(reason=None):
    """Let every kept buffer go."""
    if KEPT:
        KEPT.clear()
        KEPT_AT.clear()
        KEPT_BYTES[0] = 0
        STATS["kept buffers dropped"] = STATS.get("kept buffers dropped", 0) + 1


def keep_expire(now=None):
    """Drop the shapes nothing retired or asked for lately."""
    if not KEPT:
        return
    now = time.monotonic() if now is None else now
    for key in [k for k in KEPT if now - KEPT_AT.get(k, now) > KEEP_S]:
        KEPT_BYTES[0] -= sum(int(k.nbytes) + int(v.nbytes) for k, v in KEPT.pop(key))
        KEPT_AT.pop(key, None)


def keep_put(keys, values):
    """Keep a retired buffer's two arrays for the next write of that shape. The caller holds no other name for
    them: a second name would see the next write."""
    size = int(keys.nbytes) + int(values.nbytes)
    if size > KEEP:
        return False
    ok = KEEP_OK[0]
    if ok is not None and not ok():
        keep_drop()
        return False
    key = (threading.get_ident(), tuple(keys.shape), tuple(values.shape), keys.dtype, values.dtype)
    now = time.monotonic()
    keep_expire(now)
    pairs = KEPT.pop(key, [])              # (re-inserted last: the most recently used shape)
    pairs.append((keys, values))
    KEPT[key] = pairs
    KEPT_AT[key] = now
    KEPT_BYTES[0] += size
    while KEPT_BYTES[0] > KEEP:
        oldest = next(iter(KEPT))
        k, v = KEPT[oldest].pop(0)
        KEPT_BYTES[0] -= int(k.nbytes) + int(v.nbytes)
        if not KEPT[oldest]:
            del KEPT[oldest]
            KEPT_AT.pop(oldest, None)
    STATS["MB kept, most"] = max(STATS.get("MB kept, most", 0), KEPT_BYTES[0] >> 20)
    return True


def keep_take(shape, values_shape, kdtype, vdtype):
    key = (threading.get_ident(), tuple(shape), tuple(values_shape), kdtype, vdtype)
    pairs = KEPT.get(key)
    if not pairs:
        return None
    pair = pairs.pop()
    KEPT_BYTES[0] -= int(pair[0].nbytes) + int(pair[1].nbytes)
    if pairs:
        KEPT[key] = KEPT.pop(key)              # the shape is in use: most recently used
        KEPT_AT[key] = time.monotonic()
    else:
        del KEPT[key]
        KEPT_AT.pop(key, None)
    return pair


def plan(pieces, window, quant=None):
    """Where the rows of some window buffers go in one new buffer. `pieces`: per source (first, n, pads, tails), the
    reachable keys of a source being its columns [first, n), `pads` each taken row's left padding counted from
    `first`, `tails` how many columns before `n` the row ends. Every row keeps its distance to the newest key; common
    left padding and a common tail are dropped. Returns (keys, capacity, pads, tails, moves) with one move per
    source, (lo, hi, dst): source columns [lo, hi) go to [dst, dst + hi - lo); or None when no key is left."""
    quant = quant or QUANT
    width = max(n - first for first, n, _, _ in pieces)
    shifts = [width - (n - first) for first, n, _, _ in pieces]
    pads = [p + s for (_, _, ps, _), s in zip(pieces, shifts) for p in ps]
    tails = [t for _, _, _, ts in pieces for t in ts]
    if not pads:
        return None
    drop, least = min(pads), min(tails)
    keys = width - drop - least
    if keys <= 0:
        return None
    moves = []
    for (first, n, _, _), shift in zip(pieces, shifts):
        lo = first + max(0, drop - shift)
        moves.append((lo, n - least, max(0, shift - drop)))
    edge = min(EDGE, quant // 2)
    capacity = -(-(keys + window - edge) // quant) * quant + edge
    return keys, capacity, [p - drop for p in pads], [t - least for t in tails], moves


def install_room(mx):
    """The window state class's filter, extend, merge and extract, written into a buffer with room."""
    import sys

    from mlx_lm.models.cache import ArraysCache as Plain
    from omlx.patches.inkling2 import cache as C

    missing = [n for n in ROOM_NAMES + ("ArraysCache", "KEYS", "VALUES", "PADDING") if not hasattr(C, n)]
    if missing:
        raise RuntimeError(f"omlx.patches.inkling2.cache has no {', '.join(missing)}")
    digest = room_digest(C)
    if digest not in ROOM_KNOWN:
        raise RuntimeError(f"oMLX's window buffer code is not the text this module follows ({digest})")
    Base, KEYS, VALUES, PADDING = C.ArraysCache, C.KEYS, C.VALUES, C.PADDING
    if getattr(Base.filter, "_ik_join_settle", False):
        return
    filter0, extend0, extract0, merge0 = Base.filter, Base.extend, Base.extract, Base.__dict__["merge"]

    def geometry(state):
        """A window state's rows as its buffer holds them, or None for a state this module leaves to oMLX."""
        if type(state) is not Base or getattr(state, "window", 0) <= 0 or state.cache[KEYS] is None:
            return None
        b = C._buffer(state)
        rows = int(b.keys.shape[0])
        first = C._reach(state, b)
        pads = [max(0, int(p) - first) for p in (b.pads or [0] * rows)]
        tails = [int(t) for t in b.tails] if b.tails else [0] * rows
        if len(pads) != rows or len(tails) != rows or b.n <= first:
            return None
        return b, first, pads, tails

    def write(target, sources):
        """`sources`: (geometry, rows taken) per source state. Gives `target` one buffer that holds those rows,
        with room; False (nothing changed) when there is no key to hold."""
        pieces = [(first, b.n, [pads[r] for r in sel], [tails[r] for r in sel]) for (b, first, pads, tails), sel in sources]
        got = plan(pieces, target.window)
        if got is None:
            return False
        keys, capacity, pads, tails, moves = got
        template = sources[0][0][0]
        total = sum(len(sel) for _, sel in sources)
        shape = (total, template.keys.shape[1], capacity, template.keys.shape[3])
        shape_v = (total, template.values.shape[1], capacity, template.values.shape[3])
        kept = keep_take(shape, shape_v, template.keys.dtype, template.values.dtype) if "keep" in ON else None
        reused = kept is not None
        if reused:
            # a kept buffer, written in place. Every row is written from its source's first column to the newest
            # key; what a fresh buffer has as zeros before that (rows moved right to line up) is set to zero, and
            # what lies behind the newest key is not read before it is written, as after any rejected draft
            new_k, new_v = kept
            del kept
            STATS["window states written into a kept buffer"] += 1
        else:
            new_k = mx.zeros(shape, dtype=template.keys.dtype)
            new_v = mx.zeros(shape_v, dtype=template.values.dtype)
        at = 0
        for ((b, _, _, _), sel), (lo, hi, dst) in zip(sources, moves):
            k, end = len(sel), dst + hi - lo
            if dst and reused:
                new_k[at:at + k, :, :dst] = 0
                new_v[at:at + k, :, :dst] = 0
            if hi > lo:
                # the first k rows in one write, then the rows that are not where they were
                new_k[at:at + k, :, dst:end] = b.keys[:k, :, lo:hi]
                new_v[at:at + k, :, dst:end] = b.values[:k, :, lo:hi]
                for j, r in enumerate(sel):
                    if r != j:
                        new_k[at + j, :, dst:end] = b.keys[r, :, lo:hi]
                        new_v[at + j, :, dst:end] = b.values[r, :, lo:hi]
            at += k
        nb = C._Buffer()
        nb.keys, nb.values, nb.n = new_k, new_v, keys
        nb.pads, nb.tails, nb.shown = pads, (tails if any(tails) else []), None
        target.__dict__["_omlx_window"] = nb
        C._publish(target, nb)
        STATS["window states written with room"] += 1
        return True

    def retire(b, published):
        """Keep the arrays of a buffer no state holds any more. Not one whose array is also the state's
        published slot (a state as oMLX restored or joined it), and not one with another name: whoever holds
        that object would see the next write."""
        if "keep" not in ON or b is None or b.keys is None or b.values is None or b.keys is published:
            return
        k, v = b.keys, b.values
        b.keys = b.values = b.view = None
        if sys.getrefcount(k) > 2 or sys.getrefcount(v) > 2:
            return
        keep_put(k, v)

    def rest_of(state):
        """The state without its keys: the conv windows, for oMLX's own join of those slots."""
        stub = Base(len(state.cache), window=state.window)
        stub.cache = [None if i in (KEYS, VALUES, PADDING) else c for i, c in enumerate(state.cache)]
        return stub

    def joined(states, first_ragged=False):
        """One state from `states` with room, or None where oMLX's join is to run. oMLX joins the states as they are
        published, which is right for rows that end at the newest key: it realigns the batch a row joins first
        (`first_ragged`) and expects the others so. A ragged state among those is left to it."""
        if "room" not in ON or len(states) < 2 or len({getattr(s, "window", 0) for s in states}) != 1:
            return None
        if any(C.tails(s) is not None for s in (states[1:] if first_ragged else states)):
            return None
        geo = [geometry(s) for s in states]
        if any(g is None for g in geo):
            return None
        for s, g in zip(states, geo):          # a state of several rows must say so through a conv window
            if g[0].keys.shape[0] != 1 and not any(c is not None for i, c in enumerate(s.cache) if i not in (KEYS, VALUES, PADDING)):
                return None
        made = C._join([rest_of(s) for s in states])
        if not write(made, [(g, list(range(int(g[0].keys.shape[0])))) for g in geo]):
            return None
        return made

    def filter(self, batch_indices):
        idx = [int(i) for i in (batch_indices.tolist() if hasattr(batch_indices, "tolist") else batch_indices)]
        g = geometry(self) if "room" in ON and idx else None
        if g is None or len(set(idx)) != len(idx) or max(idx) >= len(g[2]):
            STATS["window states as oMLX has them"] += 1
            return filter0(self, batch_indices)
        keys, values = self.cache[KEYS], self.cache[VALUES]
        self.cache[KEYS] = self.cache[VALUES] = None
        if not write(self, [(g, idx)]):
            self.cache[KEYS], self.cache[VALUES] = keys, values
            STATS["window states as oMLX has them"] += 1
            return filter0(self, batch_indices)
        mine = self.cache[KEYS], self.cache[VALUES], self.cache[PADDING]
        self.cache[KEYS] = self.cache[VALUES] = self.cache[PADDING] = None
        Plain.filter(self, batch_indices)        # the conv windows
        self.cache[KEYS], self.cache[VALUES], self.cache[PADDING] = mine
        retire(g[0], keys)
        return None

    def extend(self, other):
        old, published = self.__dict__.get("_omlx_window"), self.cache[KEYS]
        made = joined([self, other], first_ragged=True) if isinstance(other, Base) else None
        if made is None:
            STATS["window states as oMLX has them"] += 1
            return extend0(self, other)
        self.cache = made.cache
        self.__dict__["_omlx_window"] = made.__dict__["_omlx_window"]
        self.left_padding = None
        self.lengths = None
        if old is not None and old.view is published:      # the batch's buffer as its last decode step left it
            retire(old, published)
        return None

    def merge(cls, caches):
        made = joined(list(caches)) if cls is Base else None
        if made is None:
            return merge0.__get__(None, cls)(caches)
        return made

    def extract(self, idx):
        g = geometry(self) if "room" in ON else None
        if g is None or not any(g[3]):
            return extract0(self, idx)           # no ragged end: oMLX's extract moves nothing
        b, _, _, tails = g
        idx = int(idx)
        # what oMLX's extract returns after it has realigned the state: the row's keys from the window that a
        # realigned buffer publishes, without its padding
        start = max(0, b.n - (self.window - 1)) // C._TILE * C._TILE
        lo = max(start - tails[idx], int(b.pads[idx]) if b.pads else 0, 0)
        hi = b.n - tails[idx]
        row = Base(len(self.cache), window=self.window)
        row.cache = [None if c is None else c[idx:idx + 1] for c in self.cache]
        row.cache[KEYS] = b.keys[idx:idx + 1, :, lo:hi]
        row.cache[VALUES] = b.values[idx:idx + 1, :, lo:hi]
        row.cache[PADDING] = mx.zeros((1,), dtype=mx.int32)
        row.cache = list(row.snapshot_state())
        STATS["rows cut out"] += 1
        return row

    filter._ik_join_settle = True
    Base.filter, Base.extend, Base.extract = filter, extend, extract
    Base.merge = classmethod(merge)


def install(bg, conc):
    """Called by conc once oMLX's batch generator is patched."""
    import sys

    import mlx.core as mx
    import mlx_lm.generate                      # mlx_lm.generate the attribute is the function: take the module
    import omlx.scheduler as SCH
    from mlx_lm.generate import GenerationBatch as GB

    G = sys.modules["mlx_lm.generate"]
    if getattr(GB.filter, "_ik_join_settle", False):
        return
    missing = [n for n in ("_eval_cache_layer", "_RESTORE_POOL_FLUSH_BYTES", "BlockAwarePrefixCache") if not hasattr(SCH, n)]
    if missing or not hasattr(G, "_extend_cache"):
        raise RuntimeError(f"oMLX's scheduler has no {', '.join(missing) or '_extend_cache in mlx-lm'}")
    if "room" in ON:
        try:
            install_room(mx)
        except Exception as exc:  # noqa: BLE001  (the other words run without it)
            log.warning("inkling-kernels: join settle: room stays off: %s", exc)
            ON.discard("room")
    if "keep" in ON and "room" not in ON:
        log.warning("inkling-kernels: join settle: keep stays off: it needs room")
        ON.discard("keep")
    sched_seen = [None]

    def keep_ok():
        """Kept buffers are for a server with memory to spare: MLX's memory, with them, under half of oMLX's
        prefill target."""
        sched = sched_seen[0]
        if sched is None:
            return True
        try:
            target = int(SCH.Scheduler._prefill_peak_target(sched))
        except Exception:  # noqa: BLE001
            return True
        return target <= 0 or int(mx.get_active_memory()) + int(mx.get_cache_memory()) <= target // 2

    if "keep" in ON:
        KEEP_OK[0] = keep_ok
    eval_layer0, extend_cache0 = SCH._eval_cache_layer, G._extend_cache
    filter0, extend0 = GB.filter, GB.extend
    flush0 = SCH.BlockAwarePrefixCache._flush_restore_pool_if_over

    def flush(flush_bytes):
        """oMLX's flush with the limit raised (the word `pool`)."""
        if flush_bytes > 0:
            flush_bytes = max(flush_bytes, POOL)
        done = flush0(flush_bytes)
        if done:
            STATS["pool cleared"] += 1
        return done

    if "pool" in ON:
        SCH.BlockAwarePrefixCache._flush_restore_pool_if_over = staticmethod(flush)
    else:
        flush = flush0

    def eval_layer(layer):
        held = getattr(TLS, "held", None)
        if held is None:
            return eval_layer0(layer)
        if held is not False:
            held.append(layer)                 # evaluated with the others when the operation ends
            return None
        out = layer_arrays(layer, [])          # evaluated now, as oMLX does; the pool is looked at once, at the end
        if out:
            mx.eval(out)
        return None

    def settled(kind, caches, run):
        """Run a filter or an extend of the decoding batch: its layers evaluated at the end (once), the pool looked
        at once."""
        if getattr(TLS, "held", None) is not None:
            return run()                       # inside another settled operation: that one evaluates
        held = False
        if "once" in ON:
            size = sum(copied_bytes(c) for c in caches)
            STATS["MB copied, most"] = max(STATS["MB copied, most"], size >> 20)
            if size <= LIMIT:
                held = []
            else:
                STATS["layer by layer (over the limit)"] += 1
        TLS.held = held
        if DEBUG:
            t0, before = time.perf_counter(), (int(mx.get_cache_memory()) >> 20, int(mx.get_active_memory()) >> 20)
        try:
            return run()
        finally:
            TLS.held = None
            if DEBUG:
                t1 = time.perf_counter()
            if held:
                out = []
                for layer in held:
                    layer_arrays(layer, out)
                if out:
                    mx.eval(out)
            if DEBUG:
                mx.synchronize()
                log.warning("inkling-kernels: join settle DEBUG: %s, %d layers held, graph %.1f ms, evaluation %.1f ms; pool "
                            "%d -> %d MB, active %d -> %d MB, kept %d MB", kind, len(held or ()), 1000 * (t1 - t0),
                            1000 * (time.perf_counter() - t1), before[0], int(mx.get_cache_memory()) >> 20, before[1],
                            int(mx.get_active_memory()) >> 20, KEPT_BYTES[0] >> 20)
            flush(SCH._RESTORE_POOL_FLUSH_BYTES)
            _count(kind)

    def filter(self, keep, *args, **kwargs):
        if not keep:
            keep_drop()                        # the batch empties: nothing left to write into them
        if not self.uids or len(keep) == len(self.uids) or not keep or not ON & {"pool", "once"}:
            return filter0(self, keep, *args, **kwargs)
        return settled("filter", [self.prompt_cache], lambda: filter0(self, keep, *args, **kwargs))

    def extend_cache(cache_a, cache_b):
        if not getattr(TLS, "extending", False) or not cache_a or not cache_b:
            return extend_cache0(cache_a, cache_b)
        return settled("extend", [cache_a, cache_b], lambda: extend_cache0(cache_a, cache_b))

    def extend(self, batch):
        prev, TLS.extending = getattr(TLS, "extending", False), True
        try:
            return extend0(self, batch)
        finally:
            TLS.extending = prev

    if "clear" in ON:
        Sched = SCH.Scheduler
        lacking = [n for n in ("_schedule_deferred_metal_clear", "_clear_cache") if not hasattr(Sched, n)]
        if lacking:
            log.warning("inkling-kernels: join settle: clear stays off: oMLX's scheduler has no %s", ", ".join(lacking))
            ON.discard("clear")
        else:
            deferred0, clear0 = Sched._schedule_deferred_metal_clear, Sched._clear_cache

            def hold(self):
                """Whether a clear of the pool may wait: other requests are decoding, the pool is under the limit
                and memory is far from the prefill target."""
                sched_seen[0] = self
                if getattr(TLS, "must", 0):
                    return False
                gen = getattr(getattr(self, "batch_generator", None), "_generation_batch", None)
                if gen is None or not len(getattr(gen, "uids", ()) or ()):
                    return False
                pool = int(mx.get_cache_memory())
                if pool > max(POOL, SCH._RESTORE_POOL_FLUSH_BYTES):
                    return False
                try:
                    target = int(Sched._prefill_peak_target(self))
                except Exception:  # noqa: BLE001
                    target = 0
                return target <= 0 or int(mx.get_active_memory()) + pool + POOL <= target // 2

            def schedule_clear(self):
                if not getattr(TLS, "pacing", 0) and hold(self):
                    STATS["clears after a request held back"] += 1
                    return None
                STATS["clears after a request"] += 1
                return deferred0(self)

            def clear_cache(self):
                keep_expire()
                if getattr(TLS, "admitting", 0) and hold(self):
                    STATS["clears at a join held back"] = STATS.get("clears at a join held back", 0) + 1
                    if hasattr(self, "_prefill_chunk_pool"):
                        self._prefill_chunk_pool = None      # as oMLX's clear leaves it: measured again when needed
                    return None
                return clear0(self)

            def scoped(name, flag):
                orig = getattr(Sched, name, None)
                if orig is None:
                    return

                def run(self, *args, **kwargs):
                    if flag == "must":
                        keep_drop()            # oMLX frees memory because it needs it
                    setattr(TLS, flag, getattr(TLS, flag, 0) + 1)
                    try:
                        return orig(self, *args, **kwargs)
                    finally:
                        setattr(TLS, flag, getattr(TLS, flag, 1) - 1)

                setattr(Sched, name, run)

            # the clears oMLX makes while it admits a request (around a short prefill, the insert, the store of a
            # finished request's cache) may wait; one made because memory is needed never does
            for name in ("_schedule_waiting", "_do_external_prefill", "_finalize_chunked_prefill_cache_for_insert",
                         "_complete_chunked_prefill", "_clear_pool_before_store"):
                scoped(name, "admitting")
            for name in ("release_moe_offload_slots", "_reclaim_prefill_headroom", "fail_all_requests", "_fail_packed_prefill"):
                scoped(name, "must")
            scoped("_pace_early_kv_growth", "pacing")          # a grown KV bank's old buffer: oMLX's clear, as it is
            # the prefill reserve clears the pool after every cache it grows ("nothing later reuses these sizes"):
            # for a short prompt beside decoding requests there is next to nothing to return
            reserve0, sync_clear0 = getattr(Sched, "_reserve_prefill_capacity", None), getattr(SCH, "_sync_and_clear_cache", None)
            if reserve0 is not None and sync_clear0 is not None:
                def reserve(self, cache_list, tokens, *args, **kwargs):
                    prev = getattr(TLS, "reserving", None)
                    TLS.reserving = self if 0 < int(tokens or 0) <= SHORT else None
                    try:
                        return reserve0(self, cache_list, tokens, *args, **kwargs)
                    finally:
                        TLS.reserving = prev

                def sync_clear(*args, **kwargs):
                    sched = getattr(TLS, "reserving", None)
                    if sched is not None and hold(sched):
                        STATS["clears at a join held back"] = STATS.get("clears at a join held back", 0) + 1
                        return None
                    return sync_clear0(*args, **kwargs)

                Sched._reserve_prefill_capacity = reserve
                SCH._sync_and_clear_cache = sync_clear
            Sched._schedule_deferred_metal_clear = schedule_clear
            Sched._clear_cache = clear_cache
    if DEBUG:                                   # who clears the pool: one line per clear, with its callers
        import traceback

        mx_clear = mx.clear_cache

        def clear_logged(*a, **k):
            pool = int(mx.get_cache_memory()) >> 20
            if pool > 256:
                stack = [f"{f.name}:{f.lineno}" for f in traceback.extract_stack(limit=7)[:-1]]
                log.warning("inkling-kernels: join settle DEBUG: pool of %d MB cleared by %s", pool, " < ".join(reversed(stack)))
            return mx_clear(*a, **k)

        mx.clear_cache = clear_logged
    filter._ik_join_settle = True
    if ON & {"pool", "once"}:
        SCH._eval_cache_layer = eval_layer
        G._extend_cache = extend_cache
        GB.extend = extend
    if ON & {"pool", "once", "keep"}:
        GB.filter = filter
    log.warning("inkling-kernels: join settle on (%s): a join or a leaving row writes the window states once, with room, "
                "and keeps the buffer pool", ",".join(sorted(ON)))


def activate() -> bool:
    if not ON:
        return False
    unknown = ON - WORDS
    if unknown:
        raise ValueError(f"INKLING_JOIN_SETTLE: unknown word(s) {sorted(unknown)}")
    import conc

    if install not in conc.POST_PATCH:
        conc.POST_PATCH.append(install)
    return True
