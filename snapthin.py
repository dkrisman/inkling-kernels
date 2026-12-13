"""Fewer sliding-window snapshots in the prompt cache (INKLING_SNAP_EVERY=N; default off).

Next to the KV blocks of the full-attention layers, oMLX keeps the state of every other layer (for Inkling 2: the
40 sliding-window visits' last 1,024 rows, 168 MB as bf16, plus small convolution states) once per stored block
of 2,048 tokens, in `_gdn_sidecars/`: 82 KB per token, against 9.4 KB for the packed KV blocks. A restore needs
exactly one of them, the one at the block it ends on, and oMLX already walks back to the newest block that has one
and prefills from there ("Split-GDN restore: select the newest endpoint ... whose recurrent sidecar matches").

With this, a stored sequence keeps a snapshot
  - at its end (the tail at the prompt's end, or the last block), as before: the next turn restores there;
  - at the last INKLING_SNAP_RECENT block boundaries before its end (default 4: an edited last message still
    restores within 2,048 tokens of where it diverges, when the message is under ~8k tokens);
  - at every Nth block boundary before that (N = INKLING_SNAP_EVERY): a conversation that branches from an older
    point restores at most N blocks earlier and prefills that much more;
  - at the block boundaries named in INKLING_SNAP_EARLY (block numbers; 4,5,6,7 are the boundaries at 8,192 to
    14,336 tokens; default none). Before the first Nth boundary nothing else is kept, so a conversation that
    branches there restores nothing and prefills from its first token; the ones named here bound that (with 4,5,6,7 a branch at 8k-16k tokens restores as without thinning, for 0.63 GB per long conversation).
    Boundaries under the packed cache's threshold (INKLING_KV_PACK_MIN, 8,192 tokens: blocks 1-3) are not worth
    naming with INKLING_KV_SHORT=exact: a request that short never restores from a packed conversation.
The others are not captured during prefill (no 168 MB write on the inference thread for them), not committed at
the store, and removed once a growing conversation's end has moved past them. Tails (shared system prefix, branch
points) are never touched. Stock oMLX stops a store at a block that has no snapshot; here the store goes on, since
the missing ones are meant to be missing.

`activate()` is called from omlx_hook/sitecustomize.py when INKLING_SNAP_EVERY is 2 or more.
"""
from __future__ import annotations

import logging
import os
import threading
import weakref

log = logging.getLogger("inkling_kernels")
EVERY = int(os.environ.get("INKLING_SNAP_EVERY", "0") or 0)
RECENT = int(os.environ.get("INKLING_SNAP_RECENT", "4") or 0)
EARLY = frozenset(int(k) for k in os.environ.get("INKLING_SNAP_EARLY", "").split(",") if k.strip())
STATS = {"not_captured": 0, "not_committed": 0, "removed": 0, "kept_going": 0, "stores": 0}
_TLS = threading.local()
_ORIG = {}
_CACHES = weakref.WeakSet()          # the prefix caches of Inkling schedulers
_KNOWN = weakref.WeakKeyDictionary()  # scheduler -> bool


def keep(tc: int, end: int, block: int, every: int = 0, recent: int = -1, early=None) -> bool:
    """Whether the snapshot at `tc` tokens stays, in a stored sequence of `end` tokens."""
    every = every or EVERY
    recent = RECENT if recent < 0 else recent
    if every < 2 or block <= 0 or tc % block:
        return True                                  # off, or a tail
    if tc >= end - recent * block:
        return True                                  # the end and the boundaries just before it
    k = tc // block
    return k % every == 0 or k in (EARLY if early is None else early)


def _on(scheduler) -> bool:
    try:
        known = _KNOWN.get(scheduler)
        if known is None:
            import storetail

            known = _KNOWN[scheduler] = storetail._is_inkling(getattr(scheduler, "model", None))
        if known:
            cache = getattr(scheduler, "block_aware_cache", None)
            if cache is not None:
                _CACHES.add(cache)
        return known
    except Exception:  # noqa: BLE001
        return False


def prune(cache, table, types) -> int:
    """Remove the snapshots of the chain's blocks that the rule no longer keeps (the end has moved on)."""
    ssd = cache.paged_ssd_cache
    if ssd is None or not types or not cache._gdn_split_layout_supported(types):
        return 0
    build = getattr(ssd, "gdn_cache_signature_for", None) or ssd.cache_signature_for
    signature = build(model_name=cache.paged_cache.model_name, num_layers=len(types), block_size=cache.block_size,
                      layer_cache_types=types)
    blocks = [cache.paged_cache.allocated_blocks.get(b) for b in table.block_ids]
    if any(b is None for b in blocks):
        return 0
    end, tc, gone = sum(int(b.token_count) for b in blocks), 0, 0
    for b in blocks:
        tc += int(b.token_count)
        if b.block_hash and not keep(tc, end, int(cache.block_size)) and ssd.has_gdn_checkpoint(b.block_hash, signature):
            gone += bool(ssd.forget_gdn_checkpoint(b.block_hash, signature))
    return gone


def activate() -> bool:
    if "store" in _ORIG:
        return True
    if EVERY < 2:
        return False
    import omlx.cache.prefix_cache as PC
    import omlx.scheduler as SCH

    import omlxcheck

    if not omlxcheck.ok("snapthin"):
        return False
    C, S = PC.BlockAwarePrefixCache, SCH.Scheduler
    emit0, tail0, override0 = S._emit_prefill_boundary_snapshot, S._emit_prefill_tail_snapshot, S._get_boundary_store_override
    store0, commit0 = C.store_cache, C._commit_split_gdn_checkpoint
    for name in ("_gdn_split_layout_supported", "_has_split_gdn_checkpoint"):
        getattr(C, name)                                # resolved before anything is assigned

    def _emit_prefill_boundary_snapshot(self, request, prompt_cache, total_tokens):
        if _on(self):
            try:
                block = int(self.config.paged_cache_block_size)
                end = int(getattr(request, "num_prompt_tokens", 0) or len(getattr(request, "prompt_token_ids", None) or ()))
                if end and not keep(int(total_tokens), end, block):
                    STATS["not_captured"] += 1
                    return None
            except Exception:  # noqa: BLE001
                pass
        return emit0(self, request, prompt_cache, total_tokens)

    def _emit_prefill_tail_snapshot(self, *args, **kwargs):
        _on(self)
        return tail0(self, *args, **kwargs)

    def _get_boundary_store_override(self, *args, **kwargs):
        _on(self)
        return override0(self, *args, **kwargs)

    def _commit_split_gdn_checkpoint(self, boundary_snapshots, token_count, block_hash, layer_cache_types, layer_meta_states):
        end = getattr(_TLS, "end", 0)
        if not end:
            return commit0(self, boundary_snapshots, token_count, block_hash, layer_cache_types, layer_meta_states)
        _TLS.types = layer_cache_types
        if not keep(int(token_count), end, int(self.block_size)):
            STATS["not_committed"] += 1
            return True
        done = commit0(self, boundary_snapshots, token_count, block_hash, layer_cache_types, layer_meta_states)
        if not done and token_count < end and token_count % self.block_size == 0:
            STATS["kept_going"] += 1                     # an interior block without a snapshot does not end the store
            return True
        return done

    def store_cache(self, request_id, tokens, cache_data, *args, **kwargs):
        if self not in _CACHES or kwargs.get("_store_exact_terminal"):
            return store0(self, request_id, tokens, cache_data, *args, **kwargs)
        prev = getattr(_TLS, "end", 0), getattr(_TLS, "types", None)
        _TLS.end, _TLS.types = len(tokens), None
        try:
            table = store0(self, request_id, tokens, cache_data, *args, **kwargs)
            types = _TLS.types or getattr(self.paged_ssd_cache, "_expected_layer_cache_types", None)
        finally:
            _TLS.end, _TLS.types = prev
        STATS["stores"] += 1
        try:
            if table is not None and getattr(table, "block_ids", None):
                gone = prune(self, table, list(types) if types else None)
                STATS["removed"] += gone
        except Exception:  # noqa: BLE001
            log.exception("inkling-kernels: snapthin: removing old snapshots failed (the store itself is complete)")
        if STATS["stores"] in (1, 10, 100) or STATS["stores"] % 1000 == 0:
            log.warning("inkling-kernels: snapthin: %d stores so far; snapshots not captured %d, not committed %d, removed later %d; "
                        "stores that went on past a block without one %d", STATS["stores"], STATS["not_captured"], STATS["not_committed"],
                        STATS["removed"], STATS["kept_going"])
        return table

    _ORIG.update(emit=emit0, tail=tail0, override=override0, store=store0, commit=commit0)
    S._emit_prefill_boundary_snapshot = _emit_prefill_boundary_snapshot
    S._emit_prefill_tail_snapshot = _emit_prefill_tail_snapshot
    S._get_boundary_store_override = _get_boundary_store_override
    C._commit_split_gdn_checkpoint = _commit_split_gdn_checkpoint
    C.store_cache = store_cache
    log.warning("inkling-kernels: snapthin on: a stored conversation keeps its sliding-window snapshot at the end, at the last %d block "
                "boundaries before it and at every %dth boundary further back%s", RECENT, EVERY,
                (", and at boundaries " + ",".join(str(k) for k in sorted(EARLY))) if EARLY else "")
    return True
