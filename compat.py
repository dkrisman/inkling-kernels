"""Small shims for differences between oMLX versions the hook supports."""
from __future__ import annotations

import inspect


def verify_caller(orig):
    """oMLX's ``_verify_stochastic`` (or a hook's wrapper of it), callable with ``allow_nucleus=`` either way.

    0.8.4 and 0.8.5 take ``allow_nucleus``; oMLX main after jundot/omlx#6074 drops it (the nucleus verify always runs and
    a predraft is dropped when the host redraws). The hook's wrappers keep passing it: where the function below them no
    longer takes it, it is left out, which is what that version does anyway."""
    try:
        takes = "allow_nucleus" in inspect.signature(orig).parameters
    except (TypeError, ValueError):
        takes = True
    if takes:
        return orig

    def call(sampler, combined_lp, drafts, draft_accept_lps, *, allow_nucleus=True):
        return orig(sampler, combined_lp, drafts, draft_accept_lps)

    return call
