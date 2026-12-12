"""Packed KV on the server (NOTES.md, "the packed KV cache"; INKLING_KERNELS=...,kvpack; default off).

  INKLING_KV_FORMAT=fit4|nvfp4|balanced|fp8|K:V   the profile (kvcore.PROFILES); unset: this module does nothing
  INKLING_KV_PACK_MIN=32768                        rows from which a request's full-attention caches are packed
  INKLING_KV_TAIL=1024                             newest rows kept exact
  INKLING_KV_HOLD=4096                             generated rows for which a prompt's last rows stay exact (0: off)
  INKLING_KV_STORE=packed|rows|dense               how a packed cache is written to the prompt cache (default packed)
  INKLING_KV_BATCH=mtp|cycles                      a batch that holds a packed request: oMLX's batched MTP (default),
                                                   or every request on its own cycle (as)
  INKLING_KV_SPLIT=N|all                           a dense request of N rows or more that is four times the typical
                                                   row of its batch is held apart like a packed one (0: off);
                                                   all: every batch holds its rows apart, whatever their lengths
  INKLING_KV_SHORT=decode|exact                    a request under PACK_MIN tokens whose prefix was first stored by a
                                                   packed request: decode restores those rows quantized (default);
                                                   exact stops the restore at the first block that holds records,
                                                   prefills the rest, and the exact blocks it then stores replace them
  INKLING_KV_TRACE=N                               debugging: log MLX memory every N packed prefill calls, and the
                                                   caller of every whole-history decode

How it fits oMLX without teaching every cache site a new class:

- Caches are born as they are today (mlx-lm KVCache from `Model.make_cache`), so every request under PACK_MIN rows
  runs today's objects and today's paths, bit for bit.
- When a full-attention visit of a single request reaches PACK_MIN rows, `attend` turns that KVCache into a
  kvcore.PackedKV *in place* (`PackedKV.adopt`: same object, new class), packs it, and from then on reads it with
  kvattn (decode and verify blocks) or kvprefill (prefill blocks).
- A PackedKV keeps the class *name* "KVCache": oMLX finds its prompt-cache handler, its SSD layer signature and
  its sliceable-type lists by class name.
- The prompt cache (INKLING_KV_STORE). `packed` (milestone M5, kvdisk.py): the records go to disk as they are and
  a restore rebuilds the packed cache from them, so neither direction holds the history as bf16. Blocks keep
  oMLX's layout of two arrays per layer; the dtype says whether a block is exact rows (bf16, as today), records
  (uint8) or records plus the exact rows a stored prompt ends with (uint16). Exact blocks written by requests
  under PACK_MIN, or by a server without kvpack, are read too and encoded once. Blocks that hold records carry
  this profile in their signature's `numerics`, so a server without kvpack, or with another profile, does not
  index them. A restore of fewer than PACK_MIN rows comes back as a plain KVCache of the decoded rows.
  `rows` (M4): blocks are written in today's dense layout, decoded block by block (`kvcore.Rows`), and a restored
  prefix is a plain KVCache that is packed again on its first visit. `dense`: as `rows`, but the whole history
  is decoded first (25 GB at 738k tokens, held in MLX's buffer pool until the next request).
- Batches. A batch layer with a packed row becomes a `PackedBatch`: a holder of the rows' own caches (nothing is
  merged, nothing decoded), and a batched forward runs these layers' attention row by row, each row on its own
  cache. It implements oMLX's per-row trim protocol (`_omlx_ragged_trim`, `trim_rows`), so the batch stays on
  oMLX's batched MTP forward with its per-row rollback. Short requests next to a long packed one then do not pay
  for its length: a plain batch cache pads every row to the longest (16 short requests next to one of 60k tokens:
  223 tok/s dense, 469 here). When the last packed row leaves, the layer goes back to a BatchKVCache.
  INKLING_KV_BATCH=cycles is the behavior: no batched MTP while a packed row is in the batch.
- oMLX's up-front prefill reserve (dense buffers for the whole prompt) is skipped for prompts that will be packed.

Not compatible with oMLX's own KV quantization (`turboquant_kv_enabled`): that converts the same caches.
"""
from __future__ import annotations

import logging
import os
import threading

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, KVCache, _BaseCache

import kvattn
import kvcore
import kvdisk
import kvprefill

log = logging.getLogger("inkling_kernels")
FORMAT = os.environ.get("INKLING_KV_FORMAT", "")
PACK_MIN = int(os.environ.get("INKLING_KV_PACK_MIN", "32768") or 32768)
TAIL = int(os.environ.get("INKLING_KV_TAIL", "1024") or 1024)
TRACE = int(os.environ.get("INKLING_KV_TRACE", "0") or 0)       # log memory and counters every N packed prefill calls
HOLD = int(os.environ.get("INKLING_KV_HOLD", "4096") or 0)      # generated rows a prompt's last rows stay exact for
STORE = os.environ.get("INKLING_KV_STORE", "packed")            # how a packed cache goes to the prompt cache (see the text)
_STORE = [STORE]            # ... as installed ("rows" when the packed layout could not be installed, or a side is bf16)
_DISK = [False]             # the packed block layout's patches are all in place
_TLS = threading.local()    # .inkling: the restore in progress on this thread is an Inkling model's
BATCH = os.environ.get("INKLING_KV_BATCH", "mtp")              # a batch with a packed row: oMLX's batched MTP, or "cycles"
_SPLIT_ENV = os.environ.get("INKLING_KV_SPLIT", "0") or "0"
SPLIT_ALL = _SPLIT_ENV == "all"                                 # every batch holds its rows apart
SPLIT = 1 if SPLIT_ALL else int(_SPLIT_ENV)                     # rows from which a much longer dense request is held apart too
SHORT = os.environ.get("INKLING_KV_SHORT", "decode")            # a request under PACK_MIN tokens that meets records: decode | exact
STATS = {"adopted": 0, "decode": 0, "prefill": 0, "slow": 0, "rows": 0, "batches": 0, "undone": 0, "stores": 0, "restores": 0,
         "short_stops": 0, "exact_wins": 0}
_ORIG = {}
_SEEN = set()
PackedKV = kvcore.PackedKV


def _packed(c) -> bool:
    return type(c) is PackedKV and c.packed


class PackedBatch(_BaseCache):
    """A batch layer whose rows stay single-request caches (PackedKV or dense KVCache), held by reference."""

    def __init__(self, rows):
        self.rows = list(rows)
        STATS["batches"] += 1

    @classmethod
    def merge(cls, caches):
        rows = []
        for c in caches:
            rows += c.rows if type(c) is PackedBatch else [c]
        return cls(rows)

    def extract(self, idx):
        return self.rows[int(idx)]

    def filter(self, batch_indices):
        idx = batch_indices.tolist() if hasattr(batch_indices, "tolist") else list(batch_indices)
        self.rows = [self.rows[int(i)] for i in idx]
        if self.rows and not any(_packed(r) for r in self.rows) and not _outlier([r.offset for r in self.rows]):
            # no packed row and no outlier left: a BatchKVCache again
            dense = _ORIG["merge"].__get__(None, BatchKVCache)(self.rows)
            self.__class__, self.__dict__ = type(dense), dense.__dict__
            STATS["undone"] += 1

    def extend(self, other):
        if type(other) is PackedBatch:
            self.rows += other.rows
        elif isinstance(other, BatchKVCache):
            self.rows += [other.extract(i) for i in range(int(other.left_padding.shape[0]))]
        else:
            self.rows.append(other)

    keys = values = None

    @property
    def offset(self):
        return mx.array([int(r.offset) for r in self.rows], dtype=mx.int32)

    @property
    def left_padding(self):
        return mx.zeros((len(self.rows),), dtype=mx.int32)

    def size(self):
        return max((int(r.offset) for r in self.rows), default=0)

    def empty(self):
        return not self.rows

    @property
    def nbytes(self):
        return sum(r.nbytes for r in self.rows)

    @property
    def state(self):
        return [x for r in self.rows for x in r.state if isinstance(x, mx.array)]

    @state.setter
    def state(self, v):
        raise NotImplementedError("PackedBatch has no settable state: its rows are caches of their own")

    def is_trimmable(self):
        return True

    def trim(self, n):
        for r in self.rows:
            r.trim(n)
        return n

    # oMLX's batched MTP accepts a different number of drafts per row. A batch cache with this flag trims each row
    # itself (fused_batch._ragged_trim_rows calls trim_rows and marks the cache is_speculating, so the model's own
    # rollback leaves it alone), which is what lets a batch with a packed row stay on the batched path.
    _omlx_ragged_trim = True

    def trim_rows(self, counts):
        done = 0
        for r, n in zip(self.rows, counts):
            if int(n) > 0:
                done = max(done, int(r.trim(int(n))))
        return done

    def prepare(self, **kw):
        pass

    def finalize(self):
        pass


def _outlier(lengths) -> bool:
    """Whether a batch of these row lengths should hold its rows apart: one row of INKLING_KV_SPLIT rows or more
    that is at least four times the typical row. A plain batch cache pads every row to the longest, in memory and
    in every attention call."""
    if not SPLIT or len(lengths) < 2:
        return False
    if SPLIT_ALL:                                    # INKLING_KV_SPLIT=all
        return True
    ls = sorted(int(x) for x in lengths)
    return ls[-1] >= SPLIT and ls[-1] >= 4 * max(ls[(len(ls) - 1) // 2], 1)


def _lengths(c):
    """Row lengths of a single-request cache, a batch cache or a PackedBatch."""
    if type(c) is PackedBatch:
        return [int(r.offset) for r in c.rows]
    off = getattr(c, "offset", 0)
    return [int(x) for x in off.tolist()] if isinstance(off, mx.array) and off.ndim else [int(off)]


def has_packed(gen_batch) -> bool:
    """Whether a request of this generation batch holds a packed cache (its private rows or its batch layers)."""
    rows = getattr(gen_batch, "__dict__", {}).get("_ik_conc_rows")
    for cache in (rows.values() if rows else ()):
        if any(_packed(c) for c in cache):
            return True
    for c in getattr(gen_batch, "prompt_cache", None) or ():
        if type(c) is PackedBatch or _packed(c):
            return True
    return False


def _can_pack(q, kv) -> bool:
    return (kv.keys is not None and kv.keys.shape[0] == 1 and q.dtype == mx.bfloat16 and q.shape[-1] == 128
            and kv.keys.dtype == mx.bfloat16 and kvattn.KN.is_nax_available())


def _attend_packed(self, orig, q, k, v, rel, sink, kv):
    kv.append(k, v)
    length = q.shape[2]
    if length <= 16 and kvattn.supported(q, kv):
        STATS["decode"] += 1
        return kvattn.attention(q, kv, rel, sink, self.scale)
    if length > 16 and kvprefill.supported(q, kv):
        STATS["prefill"] += 1
        if TRACE and STATS["prefill"] % TRACE == 0:
            g = 2.0 ** 30
            log.warning("inkling-kernels: kvpack trace: %d rows (%d records, %d tail; record buffers %.2f GB); MLX active %.1f, "
                        "pool %.1f, peak %.1f GB; whole-history decodes %d (%d rows); %s", kv.offset, kv.P, kv.T,
                        (kv.pk.nbytes + kv.pv.nbytes) / g, mx.get_active_memory() / g, mx.get_cache_memory() / g,
                        mx.get_peak_memory() / g, kvcore.FETCHED[0], kvcore.FETCHED[1], STATS)
            mx.reset_peak_memory()
        return kvprefill.attention(q, kv, rel, sink, self.scale)
    STATS["slow"] += 1                               # no kernel for this shape: the decoded read
    k, v = kv.fetch()
    out = self._long_attention(q, k, v, rel, sink, None)
    return out if out is not None else kvattn.KN.banded_sink_attention(q, k, v, rel, sink, scale=self.scale, window=self.window)


def install(model) -> int:
    if not FORMAT or "attend" in _ORIG or not activate():
        return 0
    from omlx.patches.inkling2 import model as M

    kc, vc = _ORIG["early"]
    orig = _ORIG["attend"] = M.Inkling2Attention.attend

    def attend(self, q, k, v, rel, sink, kv, state=None):
        t = type(kv)
        if t is PackedBatch:                          # a batched forward over a held batch: row by row
            STATS["rows"] += 1
            outs = [attend(self, q[b:b + 1], k[b:b + 1], v[b:b + 1], rel[b:b + 1], sink[b:b + 1], row, state)
                    for b, row in enumerate(kv.rows)]
            return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        if kv is not None and not self.window and q.shape[0] == 1:
            if t is KVCache and kv.offset >= PACK_MIN and _can_pack(q, kv):
                PackedKV.adopt(kv, kc, vc, pack_min=PACK_MIN, tail=TAIL, hold=HOLD)
                STATS["adopted"] += 1
                if STATS["adopted"] % 8 == 1:         # once per request (8 full-attention visits)
                    log.warning("inkling-kernels: kvpack: packing a request's full-attention caches at %d rows (%s; %d caches so far)",
                                kv.offset, FORMAT, STATS["adopted"])
                t = PackedKV
            if t is PackedKV and (kv.packed or kv.offset >= kv.pack_min):
                return _attend_packed(self, orig, q, k, v, rel, sink, kv)
            # A long full-attention cache that was not packed: say why, once per type. Only where the offset is a
            # Python int: a batch cache's offset is an array, and reading it here forced a GPU sync on every
            # full-attention visit of a one-row batch (a request left alone after its batch: half speed).
            off = kv.__dict__.get("offset") if t is not PackedKV and hasattr(kv, "__dict__") else None
            if type(off) is int and off >= PACK_MIN and t.__name__ not in _SEEN:
                _SEEN.add(t.__name__)
                log.warning("inkling-kernels: kvpack: not packing a %s.%s of %d rows (exact KVCache %s, can pack %s)",
                            t.__module__, t.__name__, off, t is KVCache, t is KVCache and _can_pack(q, kv))
        return orig(self, q, k, v, rel, sink, kv, state)

    M.Inkling2Attention.attend = attend

    # batch layers: a merge or an extend that involves a packed row yields / becomes a PackedBatch
    merge0 = _ORIG["merge"] = BatchKVCache.__dict__["merge"]

    def merge(cls, caches):
        if any(_packed(c) or type(c) is PackedBatch for c in caches) or (
                SPLIT and all(type(c) is KVCache for c in caches) and _outlier([c.offset for c in caches])):
            return PackedBatch.merge(caches)
        return merge0.__get__(None, cls)(caches)

    BatchKVCache.merge = classmethod(merge)
    extend0 = _ORIG["extend"] = BatchKVCache.extend

    def extend(self, other):
        apart = type(other) is PackedBatch
        if not apart and SPLIT and type(self) is BatchKVCache and type(other) is BatchKVCache:
            apart = _outlier(_lengths(self) + _lengths(other))
        if apart:
            rows = [self.extract(i) for i in range(int(self.left_padding.shape[0]))]
            rows += other.rows if type(other) is PackedBatch else [other.extract(i) for i in range(int(other.left_padding.shape[0]))]
            self.__class__, self.__dict__ = PackedBatch, {"rows": rows}
            STATS["batches"] += 1
            return None
        return extend0(self, other)

    BatchKVCache.extend = extend

    # INKLING_KV_BATCH=cycles: no oMLX batched MTP forward while a packed row is in the batch (conc.py; requests
    # keep their own cycles, as)
    try:
        if BATCH != "cycles":
            raise ImportError("not wanted")
        import conc

        bm0 = _ORIG["batch_mode"] = conc._batch_mode

        def _batch_mode(gen_batch):
            if conc.BATCH_MIN and has_packed(gen_batch):
                if conc.BATCHED[0]:
                    conc.BATCH_STATS["leave"] += 1
                conc.BATCHED[0] = False
                return False
            return bm0(gen_batch)

        conc._batch_mode = _batch_mode
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        log.warning("inkling-kernels: kvpack: INKLING_KV_BATCH=cycles not installed (%r); batches with a packed row run oMLX's batched MTP", exc)

    if TRACE:
        import traceback

        def hook(kv, _sites=set()):                   # who still decodes a whole packed history?
            site = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(traceback.extract_stack(limit=6)[:-2]))
            if site not in _sites and len(_sites) < 12:
                _sites.add(site)
                log.warning("inkling-kernels: kvpack trace: whole-history decode of %d records from %s", kv.P, site)

        kvcore.FETCH_HOOK = hook
    log.warning("inkling-kernels: kvpack on: full-attention KV packed as %s from %d rows, tail %d; prompt-cache store %s; "
                "a batch with a packed request runs %s; a longer dense request is held apart %s; a short request that meets "
                "packed blocks %s; decode partials %s, %s fold",
                FORMAT, PACK_MIN, TAIL, _STORE[0], "oMLX's batched MTP" if BATCH != "cycles" else "per-request cycles",
                "in every batch (all rows apart)" if SPLIT_ALL else f"from {SPLIT} rows" if SPLIT else "never",
                "prefills from there and stores exact ones" if SHORT == "exact" and _DISK[0] else "restores them decoded",
                "sized by the context (INKLING_KV_CHUNK=auto)" if kvattn.AUTO and not kvattn.REC_CHUNK
                else f"of {kvattn.rec_chunk(0)} keys", kvattn.FOLD)
    return 1


def activate() -> bool:
    """The patches that do not need the model, applied when the hook starts (omlx_hook/inkling_hook.py), before
    oMLX opens its prompt cache: at start-up oMLX sweeps the blocks whose signature it does not accept, and a
    restart would drop every packed block if the signature patch only arrived with the first forward (it did
). Also the first request's restore and prefill reserve. Idempotent; False when it did nothing."""
    if not FORMAT:
        return False
    if "early" in _ORIG:
        return True
    import omlxcheck

    if not omlxcheck.ok("kvpack"):                  # this oMLX is not one kvpack was verified on: nothing is patched
        return False
    try:
        kc, vc = kvcore.profile(FORMAT)
    except Exception as exc:  # noqa: BLE001
        log.warning("inkling-kernels: kvpack off: INKLING_KV_FORMAT=%r is not a profile (%r)", FORMAT, exc)
        return False
    _ORIG["early"] = (kc, vc)
    PackedKV.__name__ = PackedKV.__qualname__ = "KVCache"       # see the module text: oMLX looks caches up by name
    if STORE == "packed" and (isinstance(kc, kvcore.Dense) or isinstance(vc, kvcore.Dense)):
        _STORE[0] = "rows"                              # a bf16 side has no records: the packed block layout is for two packed sides
        log.warning("inkling-kernels: kvpack: profile %s has a bf16 side; prompt-cache store 'rows' instead of 'packed'", FORMAT)

    # oMLX reserves dense KV capacity for the whole prompt before prefill: not for a prompt that will be packed
    try:
        import omlx.scheduler as SCH

        reserve0 = SCH.Scheduler._reserve_prefill_capacity
        collect0 = SCH._collect_cache_storage_arrays
        prepare0 = SCH.Scheduler._prepare_prefix_cache_for_request

        def _reserve_prefill_capacity(self, cache_list, tokens, request_id=None):
            if tokens >= PACK_MIN and _is_inkling(getattr(self, "model", None)):
                return 0
            return reserve0(self, cache_list, tokens, request_id)

        # oMLX evaluates a restored cache's `keys` / `values` before decode: for a packed cache, its own buffers
        def _collect_cache_storage_arrays(cache_obj):
            if type(cache_obj) is PackedKV and cache_obj.packed and not cache_obj.mirror:
                return [x for x in (cache_obj.pk, cache_obj.pv, cache_obj.tk, cache_obj.tv) if x is not None]
            return collect0(cache_obj)

        # a restore is rebuilt as a packed cache only for this model family (the handlers are shared by every model)
        def _prepare_prefix_cache_for_request(self, request, *args, **kwargs):
            prev = getattr(_TLS, "inkling", False)
            _TLS.inkling = _is_inkling(getattr(self, "model", None))
            try:
                return prepare0(self, request, *args, **kwargs)
            finally:
                _TLS.inkling = prev

        _ORIG["reserve"], _ORIG["collect"], _ORIG["prepare"] = reserve0, collect0, prepare0
        SCH.Scheduler._reserve_prefill_capacity = _reserve_prefill_capacity
        SCH._collect_cache_storage_arrays = _collect_cache_storage_arrays
        SCH.Scheduler._prepare_prefix_cache_for_request = _prepare_prefix_cache_for_request
    except Exception as exc:  # noqa: BLE001
        log.warning("inkling-kernels: kvpack: scheduler not patched (prefill reserve, restored-cache materialize, restore scope): %r", exc)
    if _STORE[0] == "packed":
        try:
            _install_disk(kc, vc)
            _DISK[0] = True
        except Exception as exc:  # noqa: BLE001
            _STORE[0] = "rows"
            log.warning("inkling-kernels: kvpack: packed prompt-cache blocks not installed, store 'rows' instead (%r)", exc)
    if _STORE[0] in ("rows", "packed"):
        try:
            from omlx.cache import type_handlers as TH

            ser0 = _ORIG["serialize"] = TH.CacheTypeHandler.serialize_state

            def serialize_state(self, cache_obj):
                if type(cache_obj) is PackedKV and cache_obj.packed and not cache_obj.mirror:
                    STATS["stores"] += 1
                    return kvdisk.rows(cache_obj) if _DISK[0] else cache_obj.rows()
                return ser0(self, cache_obj)

            TH.CacheTypeHandler.serialize_state = serialize_state
        except Exception as exc:  # noqa: BLE001
            log.warning("inkling-kernels: kvpack: prompt-cache writer not patched, it decodes the whole history (%r)", exc)
    log.warning("inkling-kernels: kvpack: cache patches in place at start-up (%s; prompt-cache store %s)", FORMAT, _STORE[0])
    return True


def _is_inkling(model) -> bool:
    """Whether a scheduler's model is an Inkling 2 (possibly inside oMLX's adapters)."""
    try:
        from omlx.patches.inkling2 import model as M

        kinds = tuple(c for c in (getattr(M, "Model", None), getattr(M, "Inkling2TextModel", None)) if c is not None)
        stack, seen = [model], 0
        while stack and seen < 12:
            m = stack.pop()
            seen += 1
            if m is None:
                continue
            if isinstance(m, kinds):
                return True
            for a in ("_language_model", "language_model", "model", "_model"):
                x = m.__dict__.get(a) if hasattr(m, "__dict__") else None
                if x is not None and x is not m:
                    stack.append(x)
    except Exception:  # noqa: BLE001
        pass
    return False


def _install_disk(kc, vc):
    """INKLING_KV_STORE=packed: the places where oMLX's prompt cache meets a packed cache (kvdisk.py). Everything is
    looked up and built first and assigned at the end, so a failure leaves none of it in place."""
    from omlx.cache import paged_ssd_cache as PS
    from omlx.cache import prefix_cache as PC
    from omlx.cache import type_handlers as TH
    from omlx.models.vlm import VLMModelAdapter

    tag = f"kvpack:{kc.name}+{vc.name}:{kvdisk.VERSION}"
    tls = threading.local()
    store0 = PC.BlockAwarePrefixCache.store_cache
    sig0, sigm0 = PS._cache_compat_signature, PS._signature_numerics
    save0 = PS.PagedSSDCacheManager.save_block
    match0 = PS.PagedSSDCacheManager._signature_numerics_match
    cat0, rec0 = TH.KVCacheHandler.concatenate_states, TH.KVCacheHandler.reconstruct_cache
    bind0 = VLMModelAdapter.restore_cache

    # 1. A store may end before the cache does (the prompt without the reply, a shared prefix): tell the rows.
    def store_cache(self, request_id, tokens, cache_data, *args, **kwargs):
        try:
            end, bound = len(tokens), None
            for i, layer in enumerate(cache_data if isinstance(cache_data, list) else ()):
                st = layer.get("state") if isinstance(layer, dict) else None
                if isinstance(st, tuple) and len(st) == 2 and isinstance(st[0], kvdisk.DiskRows):
                    bound = list(cache_data) if bound is None else bound
                    bound[i] = {**layer, "state": (st[0].until(end), st[1].until(end))}
            cache_data = cache_data if bound is None else bound
        except Exception as exc:  # noqa: BLE001
            log.warning("inkling-kernels: kvpack: store end not bound (%r)", exc)
            bound = True
        # a store of exact rows by this model family may replace packed blocks of the same tokens (INKLING_KV_SHORT=exact)
        tls.dense_store = self if SHORT == "exact" and bound is None and self.__dict__.get("_ik_inkling") else None
        try:
            return store0(self, request_id, tokens, cache_data, *args, **kwargs)
        finally:
            tls.dense_store = None

    # 2. Blocks that hold records say so in their signature, and this server reads both kinds.
    def _cache_compat_signature(**kw):
        if getattr(tls, "packed", False):
            kw["numerics"] = f"{kw.get('numerics') or ''}+{tag}".lstrip("+")
        return sig0(**kw)

    def save_block(self, block_hash, cache_data, *args, **kwargs):
        tls.packed = any(isinstance(d, (tuple, list)) and len(d) == 2 and (kvdisk.is_packed(d[0]) or kvdisk.is_packed(d[1])) for d in cache_data)
        try:
            return save0(self, block_hash, cache_data, *args, **kwargs)
        finally:
            tls.packed = False

    def _signature_numerics_match(self, cache_signature):
        if match0(self, cache_signature):
            return True
        n = sigm0(cache_signature)
        if not isinstance(n, str) or not n.endswith(tag):
            return False
        return (n[:-len(tag)].rstrip("+") or None) == self._expected_numerics

    # 3. A restore: blocks with records, or (for this model family) enough exact rows to be packed, become the
    #    packed cache directly.
    def concatenate_states(self, states):
        ks = [x.get("keys") for x in states]
        vs = [x.get("values") for x in states]
        if ks and all(isinstance(x, mx.array) and x.ndim == 4 for x in ks + vs):
            n = sum(x.shape[2] for x in ks)
            records = any(kvdisk.is_packed(x) for x in ks + vs)
            direct = (n >= PACK_MIN and getattr(_TLS, "inkling", False) and kvattn.KN.is_nax_available()
                      and all(x.shape[-1] == 128 and x.shape[0] == 1 and x.dtype == mx.bfloat16 for x in ks + vs))
            if records or direct:
                return {"keys": _Blocks(ks, n), "values": _Blocks(vs, n), "offset": n, "cache_type": self.cache_type.value}
        return cat0(self, states)

    def reconstruct_cache(self, state, meta_state=None):
        k = state.get("keys")
        if isinstance(k, _Blocks):
            STATS["restores"] += 1
            return kvdisk.build(kc, vc, k.parts, state["values"].parts, pack_min=PACK_MIN, tail=TAIL, hold=HOLD,
                                packable=kvattn.KN.is_nax_available())
        return rec0(self, state, meta_state)

    # oMLX then copies each restored layer into a cache object of the model's own class; a packed cache stays.
    def restore_cache(self, caches):
        packed = {i: c for i, c in enumerate(caches) if type(c) is PackedKV}
        if not packed:
            return bind0(self, caches)
        out = bind0(self, [None if i in packed else c for i, c in enumerate(caches)])     # None passes through
        for i, c in packed.items():
            out[i] = c
        return out

    # 4. INKLING_KV_SHORT=exact. A request under PACK_MIN tokens is otherwise exact, so it should not read rows that
    #    a packed request quantized: its prefix match stops at the first block that holds records, it prefills from
    #    there, and when it stores, its exact blocks replace the packed ones of the same tokens (a packed request
    #    that restores them later encodes them once, to the same records). The cost is one prefill per prefix.
    from omlx.cache import paged_cache as PG

    fetch0 = PC.BlockAwarePrefixCache.fetch_cache
    best0 = PC.BlockAwarePrefixCache._find_best_prefix_match
    shared0 = PG.PagedCacheManager.find_shared_prefix
    find0 = PG.PagedCacheManager.find_cached_block

    def holds_records(prefix_cache, block_hash):
        ssd = getattr(prefix_cache, "paged_ssd_cache", None)
        if ssd is None or block_hash is None:
            return False
        try:
            meta = ssd._index.get(block_hash)
            if meta is None:
                entry = ssd._pending_write_buffer_get(block_hash) or ssd._hot_cache_get(block_hash)
                meta = entry.get("block_metadata") if entry else None
            n = sigm0(getattr(meta, "cache_signature", "") or "") if meta is not None else None
        except Exception:  # noqa: BLE001
            return False
        return isinstance(n, str) and n.endswith(tag)

    def fetch_cache(self, request_id, tokens, *args, **kwargs):
        prev = (getattr(_TLS, "prefix", None), getattr(_TLS, "short", False))
        ours = getattr(_TLS, "inkling", False)
        if ours:
            self.__dict__["_ik_inkling"] = True         # the store worker has no scheduler to ask
        _TLS.prefix, _TLS.short = self, ours and len(tokens) < PACK_MIN
        try:
            return fetch0(self, request_id, tokens, *args, **kwargs)
        finally:
            _TLS.prefix, _TLS.short = prev

    def find_shared_prefix(self, tokens, *args, **kwargs):
        ids, hashes, rest = shared0(self, tokens, *args, **kwargs)
        pc = getattr(_TLS, "prefix", None)
        if ids and pc is not None and getattr(_TLS, "short", False) and getattr(pc, "paged_cache", None) is self:
            for i, h in enumerate(hashes):
                if holds_records(pc, h):
                    kept = sum(int(getattr(self.allocated_blocks.get(b), "token_count", 0) or 0) for b in ids[:i])
                    STATS["short_stops"] += 1
                    if STATS["short_stops"] <= 3 or STATS["short_stops"] % 100 == 0:
                        log.warning("inkling-kernels: kvpack: a request of %d tokens meets packed blocks after %d tokens: "
                                    "it prefills from there (INKLING_KV_SHORT=exact; %d so far)", len(tokens), kept, STATS["short_stops"])
                    return ids[:i], hashes[:i], tokens[kept:]
        return ids, hashes, rest

    def _find_best_prefix_match(self, tokens, *args, **kwargs):      # fetch_cache's second lookup (the prefix index)
        best = best0(self, tokens, *args, **kwargs)
        if best and getattr(_TLS, "short", False) and getattr(_TLS, "prefix", None) is self:
            prefix_len, ids, num_blocks, hashes = best
            for i, h in enumerate(list(hashes)[:num_blocks]):
                if holds_records(self, h):
                    return (prefix_len, ids, i, list(hashes)[:i]) if i else None
        return best

    def find_cached_block(self, tokens, parent_hash=None, extra_keys=None):
        blk = find0(self, tokens, parent_hash, extra_keys=extra_keys)
        pc = getattr(tls, "dense_store", None)
        if blk is not None and pc is not None and getattr(pc, "paged_cache", None) is self and holds_records(pc, blk.block_hash):
            pc._forget_incompatible_ssd_block(blk.block_hash, blk.block_id)     # the store then writes this block anew
            STATS["exact_wins"] += 1
            if STATS["exact_wins"] <= 3 or STATS["exact_wins"] % 100 == 0:
                log.warning("inkling-kernels: kvpack: an exact block replaces a packed one of the same tokens (%d so far)", STATS["exact_wins"])
            return None
        return blk

    _ORIG.update(store_cache=store0, signature=sig0, save_block=save0, numerics_match=match0, concatenate=cat0,
                 reconstruct=rec0, restore_cache=bind0, fetch_cache=fetch0, shared_prefix=shared0, find_block=find0,
                 best_match=best0)
    if SHORT == "exact":
        PC.BlockAwarePrefixCache.fetch_cache = fetch_cache
        PC.BlockAwarePrefixCache._find_best_prefix_match = _find_best_prefix_match
        PG.PagedCacheManager.find_shared_prefix = find_shared_prefix
        PG.PagedCacheManager.find_cached_block = find_cached_block
    PC.BlockAwarePrefixCache.store_cache = store_cache
    PS._cache_compat_signature = _cache_compat_signature
    PS.PagedSSDCacheManager.save_block = save_block
    PS.PagedSSDCacheManager._signature_numerics_match = _signature_numerics_match
    TH.KVCacheHandler.concatenate_states = concatenate_states
    TH.KVCacheHandler.reconstruct_cache = reconstruct_cache
    VLMModelAdapter.restore_cache = restore_cache


class _Blocks:
    """A restore's blocks of one side, in order, between oMLX's concatenate and reconstruct steps."""

    def __init__(self, parts, rows):
        self.parts = parts
        self.shape = tuple(parts[0].shape[:2]) + (rows, 128)
        self.dtype = mx.bfloat16


def install_text_model(text_model) -> int:      # the server hook's entry point (omlx_hook/inkling_hook.py)
    return install(text_model)
