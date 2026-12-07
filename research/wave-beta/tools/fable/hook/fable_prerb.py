"""Cache-rollback slices precomputed while the host waits for the cycle's sync (FABLE, wave beta).

oMLX rolls the 48 visit caches back after the sync (``Model.mtp_partial_rollback``): about 290
lazy slice ops, 0.25-0.28 ms of host time at the head of the next cycle, on every cycle that
rejects a draft. That work sits between the sync and the first verify commit, where the GPU has
only the queued predraft to run and every microsecond of host time is a microsecond of cycle
(wave-beta A/B ``ab-head1``: +300 us there is +0.31 ms per cycle).

The slices are a pure function of the accepted count m, and before the sync the host idles for
about 3.7 ms (the GPU is behind it). So: build the slices for every possible m there
(``precompute``, called right after the predraft is queued), and after the sync only assign the
ones for the m that happened. Same arrays, same values, the same cache state when the rollback
returns; nothing is deferred past the rollback call.

Visits 0..SKIP-1 keep the stock code: on a narrowed cycle the depth gate re-cuts those visits
(``depthgate.unwiden``) between the sync and the rollback, so their stashes are not final earlier.

FABLE_PRERB=1 enables it; FABLE_PRERB_SKIP (default 2 = INKLING_GATE_VISIT) sets SKIP;
FABLE_PRERB_MAXK (default 3) is the largest draft count it prepares (copy cycles verify up to 7).
"""
from __future__ import annotations

import logging
import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
SKIP = int(os.environ.get("FABLE_PRERB_SKIP", "2"))
MAXK = int(os.environ.get("FABLE_PRERB_MAXK", "3"))
_TAB: dict = {}
_GARBAGE: list = []      # a used table is freed during the next precompute, not after the sync
STATS = {"pre": 0, "used": 0, "stock": 0, "noop": 0, "miss": 0}
_ORIG = {}


_OWNER: dict = {}     # the Model whose mtp_partial_rollback the cycle calls, learned at its first call


def _owner(model):
    """The Inkling 2 ``Model`` that owns the text model and its args. The generator may hold a
    wrapper, so the object is taken from the first rollback call; before that, from ``model`` if it
    is the Model itself."""
    if "self" in _OWNER:
        return _OWNER["self"]
    for cand in (model, getattr(model, "language_model", None), getattr(model, "_language_model", None)):
        args = getattr(cand, "args", None)
        if cand is not None and hasattr(args, "text") and hasattr(cand, "model") \
                and hasattr(cand.model, "visit_caches"):
            return cand
    return None


def precompute(model, cache, k: int) -> bool:
    """Tables for the rollback of a k-draft verify (k + 1 rows appended to every visit of ``cache``):
    for each visit >= SKIP and each accepted count m < k, the arrays the stock rollback would set,
    as flat (list, index, value) assignments."""
    from omlx.patches.inkling2 import cache as windows

    _GARBAGE.clear()
    _TAB.clear()
    owner = _owner(model)
    if owner is None or k < 1 or k > MAXK:
        return False
    width = owner.args.text.sconv_kernel_size - 1
    visits = owner.model.visit_caches(cache)
    checks, kvs, convs = [], [], []
    # per m, three parallel lists (target list, index, value): no per-assignment tuples, which are
    # GC-tracked containers and would multiply Python's gen0 collections
    f_store = [[] for _ in range(k)]
    f_index = [[] for _ in range(k)]
    f_value = [[] for _ in range(k)]
    b_buf = [[] for _ in range(k)]           # per m: buffers, convs, key views, n, pads (parallel)
    b_conv = [[] for _ in range(k)]
    b_keys = [[] for _ in range(k)]
    b_n = [[] for _ in range(k)]
    b_pads = [[] for _ in range(k)]
    for kv, conv in visits[SKIP:]:
        padded = getattr(conv, "_omlx_verify_xp", None)
        if padded is None:
            return False                      # the stock rollback would refuse; leave it to it
        buf = None
        if kv is None:
            buf = windows._buffer(conv)
            if buf.keys is None or buf.n < k:
                return False
            base = windows.CONV
        else:
            if int(getattr(kv, "offset", 0)) < k:
                return False
            kvs.append(kv)
            base = 0
        checks.append(conv)
        checks.append(padded)
        checks.append(buf)
        convs.append(conv)
        store = conv.cache
        for m in range(k):
            rejected, keep = k - m, m + 1
            fs, fi, fv = f_store[m], f_index[m], f_value[m]
            for slot, xp in padded.items():
                fs.append(store); fi.append(base + slot); fv.append(xp[:, keep:keep + width])
            if kv is None:
                n2 = buf.n - rejected
                start = windows._floor_tile(n2 - (conv.window - 1))
                keys = buf.keys[:, :, start:n2]
                fs.append(store); fi.append(windows.KEYS); fv.append(keys)
                fs.append(store); fi.append(windows.VALUES); fv.append(buf.values[:, :, start:n2])
                b_buf[m].append(buf); b_conv[m].append(conv); b_keys[m].append(keys); b_n[m].append(n2)
                b_pads[m].append([max(0, p - start) for p in buf.pads])
    _TAB.update(owner=owner, cache=cache, k=int(k), head=visits[:SKIP], width=width,
                checks=checks, kvs=kvs, convs=convs, f_store=f_store, f_index=f_index, f_value=f_value,
                b_buf=b_buf, b_conv=b_conv, b_keys=b_keys, b_n=b_n, b_pads=b_pads)
    STATS["pre"] += 1
    return True


def _stock_visit(windows, kv, conv, rejected, keep, width) -> bool:
    """One visit of oMLX's mtp_partial_rollback loop, statement for statement."""
    padded = getattr(conv, "_omlx_verify_xp", None)
    if padded is None:
        return False
    if kv is None:
        if not windows.trim(conv, rejected):
            return False
    elif kv.trim(rejected) != rejected:
        return False
    base = windows.CONV if kv is None else 0
    for slot, xp in padded.items():
        conv[base + slot] = xp[:, keep:keep + width]
    conv._omlx_verify_xp = None
    return True


def install_inner() -> None:
    """Wrap Model.mtp_partial_rollback innermost (call before the probe and the depth gate wrap it)."""
    from omlx.patches.inkling2 import cache as windows
    from omlx.patches.inkling2 import model as M

    if "rb" in _ORIG:
        return
    orig = _ORIG["rb"] = M.Model.mtp_partial_rollback
    KEYS, PADDING = windows.KEYS, windows.PADDING

    def rollback(self, cache, accepted, num_drafts):
        _OWNER.setdefault("self", self)
        accepted, num_drafts = int(accepted), int(num_drafts)
        rejected = num_drafts - accepted
        if not _TAB:
            if rejected <= 0:
                STATS["noop"] += 1
                return True
            STATS["stock"] += 1
            return orig(self, cache, accepted, num_drafts)
        tab = dict(_TAB)
        _TAB.clear()
        _GARBAGE.append(tab)                 # freed in the next precompute (before the next sync)
        if rejected <= 0:
            STATS["noop"] += 1
            return True
        ok = tab["owner"] is self and tab["cache"] is cache and tab["k"] == num_drafts and accepted >= 0
        if ok:
            chk = tab["checks"]
            for i in range(0, len(chk), 3):
                conv, padded, buf = chk[i], chk[i + 1], chk[i + 2]
                # this cycle's verify, untouched since the precompute (windows._buffer's own test)
                if conv._omlx_verify_xp is not padded or (
                        buf is not None and (conv.__dict__.get("_omlx_window") is not buf
                                             or buf.view is not conv.cache[KEYS])):
                    ok = False
                    break
        if not ok:
            STATS["miss"] += 1               # nothing touched yet: the stock code does it all
            return orig(self, cache, accepted, num_drafts)
        keep, width = accepted + 1, tab["width"]
        for kv, conv in tab["head"]:
            if not _stock_visit(windows, kv, conv, rejected, keep, width):
                return False
        dead = tab["dead"] = []              # the replaced arrays die with the table, not here
        fs, fi, fv = tab["f_store"][accepted], tab["f_index"][accepted], tab["f_value"][accepted]
        for j in range(len(fs)):
            store, i = fs[j], fi[j]
            dead.append(store[i])
            store[i] = fv[j]
        bb, bc, bk = tab["b_buf"][accepted], tab["b_conv"][accepted], tab["b_keys"][accepted]
        bn, bp = tab["b_n"][accepted], tab["b_pads"][accepted]
        for j in range(len(bb)):
            buf, conv, pads = bb[j], bc[j], bp[j]
            buf.view, buf.n = bk[j], bn[j]
            if pads != buf.shown or conv.cache[PADDING] is None:
                conv.cache[PADDING] = mx.array(pads, dtype=mx.int32)
                buf.shown = pads
        for kv in tab["kvs"]:
            if kv.trim(rejected) != rejected:
                return False
        for conv in tab["convs"]:
            conv._omlx_verify_xp = None
        STATS["used"] += 1
        return True

    M.Model.mtp_partial_rollback = rollback


def install_outer() -> None:
    """Precompute right after the predraft is queued (the host then waits for the sync)."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    if "pd" in _ORIG:
        return
    orig = _ORIG["pd"] = bg._predraft

    def predraft(gen_batch, state, drafter, captured, host_arr, m_arr, anchor):
        out = orig(gen_batch, state, drafter, captured, host_arr, m_arr, anchor)
        try:
            k = int(state.drafts.shape[0])
            try:
                import depthgate as G

                c = G._CYC
                if c is not None and c.get("used"):
                    k = min(k, int(c["j"]))       # a narrowed cycle rolls back as a j-draft verify
            except ImportError:
                pass
            precompute(gen_batch.model, gen_batch.prompt_cache, k)
        except Exception as exc:  # noqa: BLE001
            _TAB.clear()
            STATS["fail"] = STATS.get("fail", 0) + 1
            if STATS["fail"] <= 3:
                log.warning("fable prerb: precompute failed: %r", exc)
        STATS["cycles"] = STATS.get("cycles", 0) + 1
        if STATS["cycles"] % 2000 == 0:
            log.warning("fable prerb: %s", STATS)
        return out

    bg._predraft = predraft
    orig_clear = _ORIG["clear"] = bg._clear_rollback

    def clear_rollback(prompt_cache):
        if _TAB:
            _GARBAGE.append(dict(_TAB))
            _TAB.clear()
        return orig_clear(prompt_cache)

    bg._clear_rollback = clear_rollback
    log.warning("fable prerb: rollback slices precomputed before the sync (visits >= %d, k <= %d)", SKIP, MAXK)
