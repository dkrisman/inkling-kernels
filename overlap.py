"""Overlap graph building with GPU execution in short forwards (MTP verify, decode).

oMLX's MTP cycle has one host sync per cycle: it must know how many drafts were accepted
before it can build the next verify forward, so the ~2 ms of Python/MLX graph building for
48 layer visits runs while the GPU is idle. Here the text model submits the partial graph
(``mx.async_eval(h)``) every ``EVERY`` layer visits while it keeps building, so the GPU starts
on the first visits while Python builds the rest. Nothing about the computation changes (same
ops, same order, bit-identical results); only when work is submitted.

Only for forwards of 1..MAX_ROWS rows with a cache (decode / verify); prefill is untouched.
"""

from __future__ import annotations

import os
import threading
import weakref

import mlx.core as mx

EVERY = int(os.environ.get("INKLING_OVERLAP_EVERY", "4"))
# extra early submits (visit numbers) so the GPU starts sooner at the head of a cycle
EARLY = frozenset(int(x) for x in os.environ.get("INKLING_OVERLAP_EARLY", "").split(",") if x)
MAX_ROWS = int(__import__("os").environ.get("INKLING_OVERLAP_ROWS", __import__("os").environ.get("INKLING_WIDE_ROWS", "16")))
HOST_DIET = os.environ.get("INKLING_HOST_DIET", "0") == "1"
_ORIG_LAYER = None
_ORIG_MODEL = None
_DIET_INSTALLED = False
_MEMO_MODELS = []   # weak references to text models that hold a visit-cache memo (nn.Module is a dict: not hashable)


def forget_caches():
    """Drop every model's memo of its last visited cache. The memo holds each cache entry of that request, so
    without this the last request's whole KV stays referenced from the model until another request replaces it
    (33 KB per context token)."""
    for ref in _MEMO_MODELS:
        m = ref()
        if m is not None:
            m.__dict__.pop("_ik_vc_last", None)


def _hook_remove():
    """oMLX releases a finished request's cache references in BatchGenerator.remove: forget the memo there too.
    Checked each time a memo is stored, because oMLX assigns BatchGenerator.remove when it applies its MTP patch,
    which can be after this module is installed."""
    try:
        from mlx_lm.generate import BatchGenerator
    except Exception:
        return
    cur = BatchGenerator.remove
    if getattr(cur, "_ik_forget", False):
        return

    def remove(self, *args, **kwargs):
        try:
            return cur(self, *args, **kwargs)
        finally:
            forget_caches()

    remove._ik_forget = True
    BatchGenerator.remove = remove
class _Visit(threading.local):
    """Layer visits into the short forward in progress, per thread (INKLING_CONC=lanes runs verify
    forwards on worker threads); -1: not inside a short forward."""
    visit = -1


_STATE = _Visit()


def _install_host_diet(text_model):
    global _DIET_INSTALLED
    from omlx.patches.inkling2 import cache as windows
    from omlx.patches.inkling2 import model as M

    layout = text_model.cache_layout()
    object.__setattr__(text_model, "_ik_layout", layout)
    sched = tuple(
        (text_model.layers[idx], loop_pass, idx == text_model._core_start, text_model.layers[idx].sliding)
        for idx, loop_pass in text_model._schedule
    )
    object.__setattr__(text_model, "_ik_sched", sched)
    M._keep_fp32_weight(text_model.norm)

    if _DIET_INSTALLED:
        return
    _DIET_INSTALLED = True

    orig_layout = M.Inkling2TextModel.cache_layout
    def fast_cache_layout(self):
        ly = self.__dict__.get("_ik_layout")
        return ly if ly is not None else orig_layout(self)
    M.Inkling2TextModel.cache_layout = fast_cache_layout

    orig_vc = M.Inkling2TextModel.visit_caches
    def fast_visit_caches(self, cache):
        vc = self.__dict__.get("_ik_vc_last")
        n = len(cache)
        if (vc is not None and vc[0] == id(cache) and vc[1] == n and n > 0
                and vc[2] is cache[0] and vc[3] is cache[-1] and vc[4] is cache[n >> 1]):
            return vc[5]
        res = orig_vc(self, cache)
        if n > 0:
            object.__setattr__(self, "_ik_vc_last", (id(cache), n, cache[0], cache[-1], cache[n >> 1], res))
            if not any(r() is self for r in _MEMO_MODELS):
                _MEMO_MODELS.append(weakref.ref(self))
            _hook_remove()
        return res
    M.Inkling2TextModel.visit_caches = fast_visit_caches

    orig_rollback = M.Model.mtp_partial_rollback
    _FAST_GATED = os.environ.get("INKLING_OVERLAP_FAST_GATED", "1") == "1"
    _win_conv = windows.CONV
    import inspect as _inspect
    import sys as _sys
    # oMLX 0.8.4+: windows.trim takes one count per row (batch rollback); 0.8.3 took one count.
    if "counts" in _inspect.signature(windows.trim).parameters:
        _w = windows.trim
        _win_trim = lambda conv, n: _w(conv, [n])  # noqa: E731
    else:
        _win_trim = windows.trim
    def fast_rollback(self, cache, accepted, num_drafts: int) -> bool:
        dg = _sys.modules.get("depthgate")
        # per-row counts (a batch, oMLX 0.8.4+) and LoopCD's thinking flags take the stock path
        if isinstance(accepted, (list, tuple)) or getattr(self.model, "_caches_thinking_flags", False):
            return orig_rollback(self, cache, accepted, num_drafts)
        if dg is not None and dg._PENDING:
            if not _FAST_GATED:
                return orig_rollback(self, cache, accepted, num_drafts)
            # A narrowed verify (depth gate): the gate's own rollback step (re-cut the wide visits as a
            # j-draft verify), then this fast path instead of oMLX's rollback, which on 0.8.4 gathers
            # per-row windows (~190 small GPU ops per cycle) where 0.8.3 sliced.
            pend = dict(dg._PENDING)
            dg._PENDING.clear()
            j = dg.K - pend["drop"]
            if int(num_drafts) != dg.K or int(accepted) > j:
                raise RuntimeError("depth gate: unexpected rollback (%r of %r)" % (accepted, num_drafts))
            dg.unwiden(self.model.visit_caches(cache), pend["wide"], self.args.text.sconv_kernel_size - 1,
                       windows, pend["drop"])
            num_drafts = j
        rejected = int(num_drafts) - int(accepted)
        if rejected <= 0:
            return True
        keep = int(accepted) + 1
        end = keep + self.args.text.sconv_kernel_size - 1
        for kv, conv in self.model.visit_caches(cache):
            cd = conv.__dict__
            padded = cd.get("_omlx_verify_xp")
            if padded is None:
                return False
            if kv is None:
                if not _win_trim(conv, rejected):
                    return False
                base = _win_conv
            else:
                if kv.trim(rejected) != rejected:
                    return False
                base = 0
            c_list = conv.cache
            c_list[base] = padded[0][:, keep:end]
            c_list[base + 1] = padded[1][:, keep:end]
            c_list[base + 2] = padded[2][:, keep:end]
            c_list[base + 3] = padded[3][:, keep:end]
            cd["_omlx_verify_xp"] = None
        return True
    M.Model.mtp_partial_rollback = fast_rollback

    orig_rev = M.Model._omlx_mtp_row_exact_verify.fget
    def fast_rev(self) -> bool:
        v = self.__dict__.get("_ik_row_exact_verify")
        if v is None:
            v = orig_rev(self)
            object.__setattr__(self, "_ik_row_exact_verify", v)
        return v
    M.Model._omlx_mtp_row_exact_verify = property(fast_rev)


def _layer_call(self, h, blocks, cache=None, bank=None, tau=None):
    out = _ORIG_LAYER(self, h, blocks, cache=cache, bank=bank, tau=tau)
    v = _STATE.visit
    if v >= 0:
        v += 1
        _STATE.visit = v
        if v % EVERY == 0 or v in EARLY:
            mx.async_eval(out)
    return out


def _model_call(self, inputs, cache=None, input_embeddings=None, capture=None, **kw):
    # **kw: keywords a later oMLX passes to the text model go on to it; the short path below builds the whole
    # forward itself and returns the final-norm output whatever they say (a caller that skips logits ignores it)
    x = input_embeddings if input_embeddings is not None else inputs
    short = (cache is not None and x is not None and x.ndim >= 2 and 1 <= x.shape[1] <= MAX_ROWS
             and self.__dict__.get("_overlap_on", False))
    prev = _STATE.visit
    _STATE.visit = 0 if (short and EVERY > 0) else -1
    try:
        if HOST_DIET and short:
            sched = self.__dict__.get("_ik_sched")
            if sched is not None:
                from omlx.patches.inkling2 import model as M
                h = input_embeddings if input_embeddings is not None else self.embed_norm(self.embed(inputs))
                visits = self.visit_caches(cache)
                blocks = []
                prelude = bank = tau = None
                _urms = M._unit_rms
                n_vis = len(sched)
                for visit, ((layer, loop_pass, is_cs, is_sl), c) in enumerate(zip(sched, visits)):
                    if is_cs:
                        if prelude is None:
                            prelude = (h, list(blocks))
                        else:
                            bank = (blocks[len(prelude[1]) + 1:], _urms(h.astype(mx.float32)))
                            h, blocks = prelude[0], list(prelude[1])
                    if capture is not None and visit in capture:
                        capture[visit] = h
                    if not is_sl and tau is None:
                        tau = layer.attn.log_tau(c[0], h.shape[1])
                    h = layer(h, blocks, cache=c, bank=bank if loop_pass else None, tau=None if is_sl else tau)
                x_out = self.final_input(blocks, _urms(h.astype(mx.float32)))[:, :, 0]
                out = M._norm(self.norm, x_out).astype(h.dtype)
                if capture is not None and n_vis in capture:
                    capture[n_vis] = out
                return out
        return _ORIG_MODEL(self, inputs, cache, input_embeddings, capture, **kw)
    finally:
        _STATE.visit = prev


def install_text_model(text_model) -> int:
    """Patch the Inkling 2 text model and layer classes (once). Install last, after the
    other kernels, so it wraps whatever ``__call__`` they installed. Enabled only on looped
    checkpoints (Inkling 2 Mini), where it is measured; other models pass straight through."""
    global _ORIG_LAYER, _ORIG_MODEL
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None) or EVERY <= 0:
        return 0
    object.__setattr__(text_model, "_overlap_on", True)
    if _ORIG_LAYER is None:
        _ORIG_LAYER = M.Inkling2Layer.__call__
        M.Inkling2Layer.__call__ = _layer_call
        _ORIG_MODEL = M.Inkling2TextModel.__call__
        M.Inkling2TextModel.__call__ = _model_call
    if HOST_DIET:
        _install_host_diet(text_model)
    return len(text_model.layers)


def install(model) -> int:
    return install_text_model(model.model)
