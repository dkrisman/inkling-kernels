#!/usr/bin/env python3
"""snapthin.py: which sliding-window snapshots a stored sequence keeps, and the store going on without the others.
CPU only; oMLX's own classes with small stand-ins for the cache objects.

  $OMLX_PY -I tests/test_snapthin.py
"""
import os
import sys
import types
from pathlib import Path

os.environ["INKLING_SNAP_EVERY"] = "8"
os.environ["INKLING_SNAP_RECENT"] = "4"
os.environ.pop("INKLING_SNAP_EARLY", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import omlx.cache.prefix_cache as PC  # noqa: E402

import snapthin as st  # noqa: E402

bad = total = 0
B = 2048


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


# --- the rule
end = 100 * B + 700
check("a tail always stays", st.keep(end, end, B) and st.keep(3 * B + 5, end, B))
check("the last four boundaries before the end stay", all(st.keep(k * B, end, B) for k in (97, 98, 99, 100)) and not st.keep(95 * B, end, B))
check("every 8th boundary further back stays", [k for k in range(1, 96) if st.keep(k * B, end, B)] == list(range(8, 96, 8)) + [])
check("a sequence that ends on the grid keeps its end", st.keep(50 * B, 50 * B, B) and st.keep(47 * B, 50 * B, B) and not st.keep(45 * B, 50 * B, B))
check("off below 2", st.keep(5 * B, end, B, every=1) and all(st.keep(k * B, end, B, every=1) for k in range(1, 100)))
kept = sum(st.keep(k * B, 360 * B + 9, B) for k in range(1, 361)) + 1
check("a 738k-token sequence keeps about one in seven", kept == 44 + 4 + 1, f"({kept} of 361: 44 eighths, 4 recent, the tail)")
early = frozenset((1, 2, 4, 6))
check("named early boundaries stay too", [k for k in range(1, 96) if st.keep(k * B, end, B, early=early)] == [1, 2, 4, 6] + list(range(8, 96, 8)))
check("early boundaries change nothing when thinning is off", all(st.keep(k * B, end, B, every=1, early=early) for k in range(1, 100)))

# --- the wrappers, on oMLX's class
stock_commit = PC.BlockAwarePrefixCache._commit_split_gdn_checkpoint
assert st.activate()
check("activate wraps the store and the commit", PC.BlockAwarePrefixCache._commit_split_gdn_checkpoint is not stock_commit
      and PC.BlockAwarePrefixCache.store_cache is not st._ORIG["store"])


class Snaps:
    def __init__(self, have):
        self.have, self.asked = set(have), []

    def commit_gdn_checkpoint(self, tc, block_hash, **kw):
        self.asked.append(tc)
        return tc in self.have


cache = types.SimpleNamespace(block_size=B, paged_cache=types.SimpleNamespace(model_name="m"))
commit = PC.BlockAwarePrefixCache._commit_split_gdn_checkpoint
snaps = Snaps({8 * B})
st._TLS.end = 0
check("outside an Inkling store the commit is stock's", commit(cache, snaps, 5 * B, b"h", ["KVCache"], None) is False and snaps.asked == [5 * B])
st._TLS.end, snaps = end, Snaps({8 * B, 99 * B})
check("a thinned boundary is not committed and does not end the store", commit(cache, snaps, 5 * B, b"h", ["KVCache"], None) is True and not snaps.asked)
check("a kept boundary is committed", commit(cache, snaps, 8 * B, b"h", ["KVCache"], None) is True and snaps.asked == [8 * B])
check("a kept interior boundary without a snapshot does not end the store", commit(cache, snaps, 16 * B, b"h", ["KVCache"], None) is True
      and st.STATS["kept_going"] == 1)
check("the end without a snapshot fails as in stock", commit(cache, Snaps(()), end, b"h", ["KVCache"], None) is False)
st._TLS.end = 0

# --- removing the snapshots a longer sequence no longer keeps
class SSD:
    def __init__(self, have):
        self.have, self.gone = set(have), []

    def gdn_cache_signature_for(self, **kw):
        return "sig"

    def has_gdn_checkpoint(self, h, sig):
        return h in self.have

    def forget_gdn_checkpoint(self, h, sig):
        self.have.discard(h)
        self.gone.append(h)
        return True


n = 30
blocks = {i: types.SimpleNamespace(block_hash=bytes([i + 1]), token_count=B) for i in range(n)}
blocks[n] = types.SimpleNamespace(block_hash=b"tail", token_count=300)
ssd = SSD(b.block_hash for b in blocks.values())
cache = types.SimpleNamespace(block_size=B, paged_ssd_cache=ssd, _gdn_split_layout_supported=lambda t: True,
                              paged_cache=types.SimpleNamespace(model_name="m", allocated_blocks=blocks))
table = types.SimpleNamespace(block_ids=list(range(n + 1)))
gone = st.prune(cache, table, ["ArraysCache", "KVCache"])
left = sorted(i + 1 for i in range(n) if bytes([i + 1]) in ssd.have)
check("prune keeps the tail, the last four boundaries and every 8th", left == [8, 16, 24, 27, 28, 29, 30] and b"tail" in ssd.have and gone == n - 7,
      f"(boundaries left {left}, {gone} removed)")
check("a second pass removes nothing", st.prune(cache, table, ["ArraysCache", "KVCache"]) == 0)
blocks[5] = None
check("an incomplete chain is left alone", st.prune(cache, types.SimpleNamespace(block_ids=list(range(n + 1))), ["ArraysCache"]) == 0)
print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
