# E97 probe 3: oMLX 0.8.5's native batched predraft with its gate lifted. Inkling 2's DSpark loader sets
# drafter.context_copy = True (inkling2/dspark.py), and fused_batch._advance_group refuses to predraft for such a drafter,
# though the batched step never copies from context (context_copy is read nowhere else in fused_batch). This clears the
# flag for the duration of each batched _advance_group call only, so the single-row path keeps its context copy, and
# counts predraft_batch results. Runs the hook's own sitecustomize first. SIDE_PYPATH=<this dir>.
import os, sys, logging
_hook = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                     "omlx_hook", "sitecustomize.py")
exec(compile(open(_hook).read(), _hook, "exec"))
from omlx.patches.mlx_lm_mtp import fused_batch as _fb
from omlx.speculative.dflash import drafter as _dr
_log = logging.getLogger("inkling_kernels"); _n = {"queued": 0, "refused": 0, "adopted": 0, "discarded": 0}
def _report():
    t = _n["queued"] + _n["refused"]
    if t in (1, 10) or t % 2000 == 0:
        _log.warning("E97 probe3: native predraft %s", dict(_n))
_orig_ag = _fb._advance_group
def _advance_group(batch, depth, rows, replacements, *, cache=None):
    d = _fb.bg._drafter_for(batch.model) if len(rows) > 1 else None
    if d is None or not getattr(d, "context_copy", False):
        return _orig_ag(batch, depth, rows, replacements, cache=cache)
    d.context_copy = False
    try:
        return _orig_ag(batch, depth, rows, replacements, cache=cache)
    finally:
        d.context_copy = True
_fb._advance_group = _advance_group
_orig_rows = _fb._predraft_rows
def _predraft_rows(*a, **k):
    ok = _orig_rows(*a, **k); _n["queued" if ok else "refused"] += 1; _report(); return ok
_fb._predraft_rows = _predraft_rows
for _name, _key in (("adopt_predraft_batch", "adopted"), ("discard_predraft", "discarded")):
    def _wrap(orig, key):
        def f(self, *a, **k):
            _n[key] += 1; return orig(self, *a, **k)
        return f
    setattr(_dr.DFlashDrafter, _name, _wrap(getattr(_dr.DFlashDrafter, _name), _key))
print("E97 probe3 on: native batched predraft gate lifted", file=sys.stderr, flush=True)
