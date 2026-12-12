"""Packed prompt-cache blocks (NOTES.md, "the packed KV cache"): what a packed cache writes to disk and how
a cache is rebuilt from blocks, without the history ever being dense.

oMLX stores a KVCache layer of a prompt-cache block as two arrays, keys and values, cut along the row axis. This
module keeps that shape (two arrays per layer, [B, H, rows, width]) and lets the dtype say what a block holds:

  bf16   [B, H, n, 128]   exact rows: what oMLX writes for a dense cache, and what a request under PACK_MIN writes
  uint8  [B, H, n, w]     the n rows as records of the layer's codec (w = 74, 132 or 136 bytes)
  uint16 [B, H, n, W]     a container: the n rows as records, and the exact bf16 rows that end where the block
                          ends (they may start before the block). Per head a stream of little-endian words:
                          [exact rows t, record bytes w, version, 0], n * w / 2 words of records, t * 128 words
                          of bf16, zero padding to n * W.

Writing (`DiskRows`, handed to oMLX's writer in place of the arrays): every row goes to disk as its record, the
tail's rows encoded as the cache itself will encode them when it packs them (rows are independent records), so
a block never has to be rewritten once its rows leave the tail. Only the block that the stored sequence ends
with is a container: it carries the exact tail, so a restore that ends there gives the cache its exact tail back.
oMLX stores a prompt after the reply, and the stored sequence ends where the prompt did: `PackedKV(hold=N)` keeps
the prompt's last rows exact while up to N rows are generated, so they are still exact when the block is cut.

Reading (`build`): records are taken as they are, exact blocks are encoded once (as adoption would), and the
tail is the exact rows the last block provides (a container's, or a trailing run of exact blocks), topped up
with decoded records when there are fewer than `tail`. A cache restored at the end of a stored sequence equals
the live cache that stored it, byte for byte. A restore that ends inside records (a prompt that leaves the
stored one early) has a decoded tail: quantized values in the newest rows until new rows replace them. Their
records are kept (`PackedKV.ns`), so packing them later, or writing them to disk again, reuses the same bytes.
"""
from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.cache import KVCache

import kvcore

HEAD = 4            # uint16 words of a container's header
VERSION = 1


def container(rec, exact):
    """rec uint8 [B, H, n, w], exact bf16 [B, H, t, 128] -> uint16 [B, H, n, W]."""
    B, H, n, w = rec.shape
    t = exact.shape[2]
    assert w % 2 == 0 and n > 0 and t < 65536
    words = HEAD + n * (w // 2) + t * exact.shape[3]
    W = -(-words // n)
    head = mx.broadcast_to(mx.array([t, w, VERSION, 0], dtype=mx.uint16), (B, H, HEAD))
    parts = [head, rec.view(mx.uint16).reshape(B, H, -1), exact.view(mx.uint16).reshape(B, H, -1)]
    if n * W > words:
        parts.append(mx.zeros((B, H, n * W - words), dtype=mx.uint16))
    return mx.concatenate(parts, axis=2).reshape(B, H, n, W)


def parse(c, w, width=128):
    """A container -> (records uint8 [B, H, n, w], exact bf16 [B, H, t, width])."""
    B, H, n, W = c.shape
    flat = c.reshape(B, H, n * W)
    t, w0, version = (int(x) for x in flat[0, 0, :3].tolist())
    if w0 != w or version != VERSION:
        raise ValueError(f"packed block: record width {w0} / version {version}, this cache expects {w} / {VERSION}")
    a = HEAD + n * (w // 2)
    rec = flat[..., HEAD:a].view(mx.uint8).reshape(B, H, n, w)
    exact = flat[..., a:a + t * width].view(mx.bfloat16).reshape(B, H, t, width)
    return rec, exact


class DiskRows(kvcore.Rows):
    """One side of a packed cache as the prompt-cache writer sees it: `x[:, :, a:b, :]` is what goes to disk for
    rows [a, b). `end` is where the stored sequence ends (the writer may store less than the cache holds)."""

    def __init__(self, codec, rec, tail, end=None):
        super().__init__(codec, rec, tail)
        self.end = self.shape[2] if end is None else min(int(end), self.shape[2])

    def until(self, end):
        r = DiskRows(self.codec, self.rec, self.tail, end)
        r.shadow = self.shadow
        return r

    def __getitem__(self, idx):
        a, b, idx = self._span(idx)
        if a is None or not all(isinstance(i, slice) and i == slice(None) for i in idx):
            raise IndexError("a packed cache is cut into blocks along the row axis only")
        P = self.P
        parts = []
        if a < P and a < b:
            parts.append(self.rec[..., a:min(b, P), :])
        ns = 0 if self.shadow is None else self.shadow.shape[2]     # tail rows that still have their records
        if b > P:
            ta, tb = max(a, P) - P, b - P
            if ta < ns:
                parts.append(self.shadow[..., ta:min(tb, ns), :])
            if tb > ns:
                parts.append(self.codec.encode(self.tail[..., max(ta, ns):tb, :]))
        if not parts:
            return mx.zeros(tuple(self.shape[:2]) + (0, self.codec.nbytes), dtype=mx.uint8)
        rec = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
        if b >= self.end and b - P > ns:              # the stored sequence ends here: its exact rows ride along
            return container(rec, self.tail[..., ns:b - P, :])
        return rec


def rows(kv):
    """(keys, values) of a packed cache for the writer."""
    return kv.rows(DiskRows)


def is_packed(x) -> bool:
    return isinstance(x, mx.array) and x.dtype in (mx.uint8, mx.uint16)


def _side(codec, parts, tail):
    """One side's blocks in order -> (records of every row [B, H, S, w], exact rows at the end or None, whether
    those exact rows are a stored tail)."""
    recs, exact, stored = [], None, False
    run = []                                           # the trailing run of exact blocks
    for i, p in enumerate(parts):
        if p.dtype == mx.uint8:
            recs.append(p)
            run = []
        elif p.dtype == mx.uint16:
            r, e = parse(p, codec.nbytes)
            recs.append(r)
            run = []
            if i == len(parts) - 1 and e.shape[2]:
                exact, stored = e, True
        else:
            recs.append(codec.encode(p.astype(mx.bfloat16) if p.dtype != mx.bfloat16 else p))
            run.append(p)
    if run:
        e = run[-1] if len(run) == 1 else mx.concatenate(run, axis=2)
        exact = e[..., max(0, e.shape[2] - tail):, :].astype(mx.bfloat16)
    return (recs[0] if len(recs) == 1 else mx.concatenate(recs, axis=2)), exact, stored


def build(kc, vc, key_parts, value_parts, pack_min=32768, tail=1024, block=256, hold=0, packable=True):
    """Blocks in order (each bf16 exact rows, uint8 records or a uint16 container) -> the cache they restore:
    a kvcore.PackedKV in the packed state, or under `pack_min` rows a plain KVCache of the decoded rows (requests
    under `pack_min` keep today's objects and paths)."""
    rk, ek, stored = _side(kc, key_parts, tail)
    rv, ev, stored_v = _side(vc, value_parts, tail)
    stored = stored and stored_v
    S = rk.shape[2]
    te = 0 if ek is None else ek.shape[2]
    assert rv.shape[2] == S and te == (0 if ev is None else ev.shape[2]), "keys and values disagree"
    T = te if stored and te >= min(tail, S) else min(tail, S)
    P = S - T

    def tail_rows(codec, rec, e):
        if te >= T:
            return e[..., te - T:, :]
        top = codec.decode(rec[..., P:S - te, :], mx.bfloat16)        # fewer exact rows than the tail: decoded ones
        return top if e is None else mx.concatenate([top, e], axis=2)

    kv = kvcore.PackedKV(kc, vc, pack_min=pack_min, tail=tail, block=block, mirror=False, hold=hold)
    kv.packed = True
    kv.pk, kv.pv, kv.P = rk, rv, P                     # rows past P are spare capacity
    kv.tk, kv.tv, kv.T = tail_rows(kc, rk, ek), tail_rows(vc, rv, ev), T
    kv.offset = kv.anchor = S                           # a restore ends where a prompt did
    kv.ns = max(0, T - te)                              # decoded tail rows: their records are rows P.. of pk / pv
    kv.keys = kv.values = None
    mx.eval(kv.pk, kv.pv, kv.tk, kv.tv)
    if S >= pack_min and packable:                    # not packable: no kernel for a packed cache on this machine
        return kv
    k, v = kv.fetch()
    dense = KVCache()
    dense.keys, dense.values, dense.offset = k, v, S
    mx.eval(dense.keys, dense.values)
    return dense
