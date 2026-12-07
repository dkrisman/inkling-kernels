# E97 probe 2: why 0.8.5's native batched predraft does not engage: logs the gate's inputs on the first batched steps
# and every predraft_batch result. Runs the hook's own sitecustomize first. SIDE_PYPATH=<this dir>.
import os, sys, logging
_hook = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                     "omlx_hook", "sitecustomize.py")
exec(compile(open(_hook).read(), _hook, "exec"))
from omlx.patches.mlx_lm_mtp import fused_batch as _fb
from omlx.speculative.dflash import drafter as _dr
_log = logging.getLogger("inkling_kernels"); _seen = [0, 0, {}]
_orig_ag = _fb._advance_group
def _advance_group(batch, depth, rows, replacements, *, cache=None):
    if _seen[0] < 5 and len(rows) > 1:
        _seen[0] += 1
        d = _fb.bg._drafter_for(batch.model)
        _log.warning("E97 probe2: advance_group rows=%d drafter=%s predraft_batch=%s context_copy=%s fb._advance_group is ours=%s",
                     len(rows), type(d).__name__, callable(getattr(d, "predraft_batch", None)), getattr(d, "context_copy", None),
                     _fb._advance_group is not _advance_group)
    return _orig_ag(batch, depth, rows, replacements, cache=cache)
_fb._advance_group = _advance_group
_orig_pb = _dr.DFlashDrafter.predraft_batch
def predraft_batch(self, items):
    ok = _orig_pb(self, items); _seen[1] += 1; _seen[2][ok] = _seen[2].get(ok, 0) + 1
    if _seen[1] <= 3 or _seen[1] % 1000 == 0:
        _log.warning("E97 probe2: predraft_batch call %d -> %s (totals %s)", _seen[1], ok, _seen[2])
    return ok
_dr.DFlashDrafter.predraft_batch = predraft_batch
print("E97 probe2 on", file=sys.stderr, flush=True)
