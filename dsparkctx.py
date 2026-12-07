"""Experiment: give the DSpark drafter's global layer (not in ``local_layer_ids``) a long context.

oMLX keeps one ring of ``sliding_window_size - 1`` (1023) context positions for every draft layer.
With ``INKLING_DSPARK_CTX=N`` every ring holds the newest N positions, the local layers stay masked
to the newest 1023 (as trained), and the global layer attends all N. Only proposals change; the
verifier keeps the output distribution exact. ``INKLING_DSPARK_CTX_ALL=1`` lets the local layers
see N too (control arm).
"""

from __future__ import annotations

import inspect
import logging
import os
import textwrap

log = logging.getLogger("inkling_kernels")


def install() -> bool:
    n = int(os.environ.get("INKLING_DSPARK_CTX", "0") or 0)
    if n <= 0:
        return False
    from omlx.speculative.dflash import drafter as D

    cls = D.DFlashDrafter
    if getattr(cls, "_ik_ctx", None):
        return True
    local_window = {}

    orig_window = cls.window

    def window(self):
        w = orig_window.fget(self)
        local_window.setdefault(id(self), w - 1)
        return max(w, n + 1)

    src = textwrap.dedent(inspect.getsource(cls._draft_batched))
    a = "    ring_valid = (\n        (pos >= 0) & (pos >= (totals - slots)[:, None]) & (pos < totals[:, None])\n    )\n"
    assert a in src, "ring_valid not found"
    src = src.replace(a, a + (
        "    _ik_lw = _IK_LOCAL(self)\n"
        "    _ik_local = mx.concatenate([ring_valid & (pos >= (totals - _ik_lw)[:, None]),\n"
        "                                mx.ones((batch, block), dtype=mx.bool_)], axis=1)[:, None, None, :]\n"))
    b = "            mask=mask,\n            sinks=getattr(attn, \"attention_sink_bias\", None),"
    assert b in src, "sdpa call not found"
    src = src.replace(b, "            mask=(_ik_local if layer_index in _IK_LOCAL_IDS(self) else mask),\n"
                         "            sinks=getattr(attn, \"attention_sink_bias\", None),")
    assert "self.causal" in src and "query_windows" in src
    every = os.environ.get("INKLING_DSPARK_CTX_ALL") == "1"

    def local_ids(self):
        if every:
            return ()
        cfg = getattr(self.model, "config", None)
        ids = getattr(cfg, "local_layer_ids", None)
        if ids is None and isinstance(getattr(cfg, "__dict__", None), dict):
            ids = cfg.__dict__.get("local_layer_ids")
        return tuple(ids or ())

    def local_w(self):
        return local_window.get(id(self), 1023)

    g = dict(D.__dict__)
    g["_IK_LOCAL"] = local_w
    g["_IK_LOCAL_IDS"] = local_ids
    exec(compile(src, D.__file__, "exec"), g)
    cls._draft_batched = g["_draft_batched"]
    cls.window = property(window)
    cls._ik_ctx = True
    log.warning("inkling-kernels: DSpark context %d positions (local layers %s)", n,
                "unmasked" if every else "kept at the trained window")
    return True
