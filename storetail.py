"""A stored conversation ends at the prompt, not inside the reply (INKLING_STORE_TAIL=1; default off).

oMLX writes a request's prompt cache after the reply, up to the newest boundary snapshot: the tail it takes at the
end of the prompt, or, if the reply ran past a block boundary (2,048 tokens here), that boundary inside the reply
(`scheduler.select_boundary_terminal`: "the newest snapshot wins"). For this model family the second choice loses
tokens on the next turn: the conversation comes back with the reply rendered by the chat template, which differs
from the generated tokens two tokens after the prompt's end, so nothing stored inside the reply can be reused,
and the block that holds the prompt's last tokens together with the reply's first ones does not match either. The
next turn then restores only up to the last block boundary before the old prompt's end and prefills up to 2,047
prompt tokens again (1,024 on average), every turn whose reply crossed a boundary. Dense and packed caches alike.

With this, a store of an Inkling request always ends on the prompt-end tail when there is one: the selection gets
that tail's token count as its stop marker, so later boundaries are not considered. Nothing useful is lost: the
blocks past the prompt were never matched again. A prompt that ends exactly on a block boundary has no tail and
is stored as before.

`activate()` is called from omlx_hook/sitecustomize.py when INKLING_STORE_TAIL is set.
"""
from __future__ import annotations

import logging
import threading

log = logging.getLogger("inkling_kernels")
STATS = {"stores": 0, "moved": 0, "tokens": 0}
_TLS = threading.local()
_ORIG = {}


def _is_inkling(model) -> bool:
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


def prefer_tail(snapshot_counts, total_tokens, block_size, stop_at, shared_ends):
    """The stop marker that makes `select_boundary_terminal` end on the newest tail that is not a shared end, when a
    later snapshot would otherwise win; `stop_at` unchanged when there is no such tail or an earlier stop is set."""
    tails = [tc for tc in snapshot_counts if 0 < tc <= total_tokens and tc % block_size and tc not in shared_ends]
    if not tails:
        return stop_at
    tail = max(tails)
    if 0 < stop_at <= tail or tail >= total_tokens:
        return stop_at
    return tail


def selects_as_verified(select) -> bool:
    """Whether oMLX's selection still behaves as this module assumes: the newest snapshot wins (so a store ends inside
    the reply), a stop marker caps it, a shared end is no tail of the request."""
    try:
        counts, kw = [2048, 4096, 4999, 6144], {"shared_ends": {0}, "system_tail": False}
        inside = select(counts, 6500, 2048, stop_at=0, **kw)
        capped = select(counts, 6500, 2048, stop_at=4999, **kw)
        shared = select([2048, 3000, 4096], 4500, 2048, stop_at=0, shared_ends={3000}, system_tail=False)
        return (tuple(inside[:2]) == (6144, False) and tuple(capped[:2]) == (4999, True) and list(capped[2]) == [2048, 4096]
                and tuple(shared[:2]) == (4096, False))
    except Exception:  # noqa: BLE001
        return False


def activate() -> bool:
    if "select" in _ORIG:
        return True
    import omlx.scheduler as SCH

    import omlxcheck

    if not omlxcheck.ok("storetail"):
        return False
    select0 = SCH.select_boundary_terminal
    override0 = SCH.Scheduler._get_boundary_store_override
    if not selects_as_verified(select0):
        log.warning("inkling-kernels: storetail OFF: oMLX %s picks a store's end differently than the versions this was verified on "
                    "(scheduler.select_boundary_terminal). oMLX runs as it does without the switch.",
                    omlxcheck.version(omlxcheck.package_dir()))
        return False

    def select_boundary_terminal(snapshot_counts, total_tokens, block_size, *, stop_at, shared_ends, system_tail):
        if getattr(_TLS, "on", False) and not system_tail:
            counts = list(snapshot_counts)
            new = prefer_tail(counts, total_tokens, block_size, stop_at, shared_ends)
            STATS["stores"] += 1
            if new != stop_at:
                later = [tc for tc in counts if new < tc <= total_tokens and tc % block_size == 0]
                if later:                                   # a boundary inside the reply would have won
                    STATS["moved"] += 1
                    STATS["tokens"] += new - (new // block_size) * block_size
                    if STATS["moved"] <= 3 or STATS["moved"] % 200 == 0:
                        log.warning("inkling-kernels: storetail: a store ends at the prompt (%d tokens) instead of a block boundary inside "
                                    "the reply (%d); %d stores moved so far, %d prompt tokens the next turns do not prefill again",
                                    new, max(later), STATS["moved"], STATS["tokens"])
                stop_at = new
        return select0(snapshot_counts, total_tokens, block_size, stop_at=stop_at, shared_ends=shared_ends, system_tail=system_tail)

    def _get_boundary_store_override(self, *args, **kwargs):
        prev = getattr(_TLS, "on", False)
        _TLS.on = _is_inkling(getattr(self, "model", None))
        try:
            return override0(self, *args, **kwargs)
        finally:
            _TLS.on = prev

    _ORIG["select"], _ORIG["override"] = select0, override0
    SCH.select_boundary_terminal = select_boundary_terminal
    SCH.Scheduler._get_boundary_store_override = _get_boundary_store_override
    log.warning("inkling-kernels: storetail on: a stored conversation ends at the prompt, not inside the reply")
    return True
