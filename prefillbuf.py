"""Prefill under MLX's own command-buffer cap, decode under the raised one (INKLING_PREFILL_BUF_MB=50; default off).

This repository raises MLX's per-buffer caps for decoding (MLX_MAX_MB_PER_BUFFER=600, MLX_MAX_OPS_PER_BUFFER=1000:
one visit's expert weights then fit one command buffer and the GPU queue no longer drains in the middle of a verify
forward). The same caps apply to a prompt's prefill, where they only hurt: a forward over hundreds
or thousands of tokens is encoded into a few large command buffers, so the GPU starts later and every temporary a
buffer touched lives until that buffer completes. Against oMLX as released that is a later first token and a higher
peak while a long prompt prefills.

MLX 0.32 reads the caps on every check (`CommandEncoder::needs_commit`) and takes them from `mx.config`, which can
be set for the current thread. With this switch each layer visit of a forward wider than oMLX's compiled verify
width (16 tokens: a prefill chunk, or a short prompt's only forward) is evaluated as soon as it is built, with the
cap given here in force for that evaluation only. The operations and their order are the ones oMLX runs; only the
command-buffer boundaries move, back to where they are without this repository. Decode and verify forwards are not
touched.

INKLING_PREFILL_BUF_MB=MB or MB,OPS (OPS: the operations cap for the same evaluations; left alone if absent).
`activate()` is called from omlx_hook/sitecustomize.py when INKLING_PREFILL_BUF_MB is set.
"""
from __future__ import annotations

import logging
import os
import threading

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
STATS = {"forwards": 0, "evals": 0}
_TLS = threading.local()
_ORIG = {}


def _caps() -> dict:
    mb, _, ops = os.environ.get("INKLING_PREFILL_BUF_MB", "").partition(",")
    caps = {"MLX_MAX_MB_PER_BUFFER": int(mb)}
    if ops:
        caps["MLX_MAX_OPS_PER_BUFFER"] = int(ops)
    if min(caps.values()) <= 0:
        raise ValueError("INKLING_PREFILL_BUF_MB: the caps must be positive")
    return caps


def activate() -> None:
    from omlx.patches.inkling2 import model as M

    if _ORIG:
        return
    if not hasattr(getattr(mx, "config", None), "scoped_update"):
        raise RuntimeError("this MLX has no mx.config.scoped_update (needs MLX 0.32)")
    caps = _caps()
    wide = int(M._COMPILED_MAX_TOKENS)
    _ORIG["model"] = model_call = M.Inkling2TextModel.__call__
    _ORIG["layer"] = layer_call = M.Inkling2Layer.__call__
    scoped, async_eval = mx.config.scoped_update, mx.async_eval

    # **kw: keywords a later oMLX passes to the text model (`skip_logits` on a prefill chunk) go on unchanged
    def call(self, inputs, cache=None, input_embeddings=None, capture=None, **kw):
        x = input_embeddings if input_embeddings is not None else inputs
        if x is None or x.ndim < 2 or x.shape[1] <= wide:
            return model_call(self, inputs, cache, input_embeddings, capture, **kw)
        prev = getattr(_TLS, "on", False)
        _TLS.on = True
        STATS["forwards"] += 1
        try:
            return model_call(self, inputs, cache, input_embeddings, capture, **kw)
        finally:
            _TLS.on = prev

    def layer(self, h, blocks, cache=None, bank=None, tau=None):
        out = layer_call(self, h, blocks, cache=cache, bank=bank, tau=tau)
        if getattr(_TLS, "on", False):
            with scoped(**caps):
                async_eval(out)
            STATS["evals"] += 1
        return out

    # An oMLX whose prefill runs several requests' chunks in one forward does so through its own layer method,
    # not __call__: the same evaluation per visit there (the forward is one wide forward under the flag above).
    packed_call = getattr(M.Inkling2Layer, "_packed_call", None)
    if packed_call is not None:
        _ORIG["packed"] = packed_call

        def packed(self, h, *args, **kw):
            out = packed_call(self, h, *args, **kw)
            if getattr(_TLS, "on", False) and isinstance(out, mx.array):
                with scoped(**caps):
                    async_eval(out)
                STATS["evals"] += 1
            return out

        M.Inkling2Layer._packed_call = packed
    M.Inkling2TextModel.__call__ = call
    M.Inkling2Layer.__call__ = layer
    log.warning("inkling-kernels: prefill evaluated per visit under %s",
                ", ".join(f"{k}={v}" for k, v in caps.items()))
