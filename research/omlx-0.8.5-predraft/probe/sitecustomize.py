# E97 probe: counts oMLX 0.8.5's native batched predraft (fused_batch._predraft_rows: queued / refused) and drafter
# discards, logged every 500 calls, then runs the hook's own sitecustomize. Put first on PYTHONPATH (SIDE_PYPATH).
import os, sys, logging
_hook = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                     "omlx_hook", "sitecustomize.py")
exec(compile(open(_hook).read(), _hook, "exec"))
from omlx.patches.mlx_lm_mtp import fused_batch as _fb
from omlx.speculative.dflash import drafter as _dr
_log = logging.getLogger("inkling_kernels"); _n = {"queued": 0, "refused": 0, "discard": 0}
def _report():
    if sum(_n.values()) % 500 == 0:
        _log.warning("E97 probe: native predraft %s", dict(_n))
_orig_rows = _fb._predraft_rows
def _predraft_rows(*a, **k):
    ok = _orig_rows(*a, **k); _n["queued" if ok else "refused"] += 1; _report(); return ok
_fb._predraft_rows = _predraft_rows
_orig_disc = _dr.DFlashDrafter.discard_predraft
def discard_predraft(self):
    _n["discard"] += 1; _report(); return _orig_disc(self)
_dr.DFlashDrafter.discard_predraft = discard_predraft
print("E97 probe: native predraft counters on", file=sys.stderr, flush=True)
