# E100: stock oMLX main (no inkling-kernels hook). Counts batched predrafts (fused_batch._predraft_rows: queued /
# refused) and batched _advance_group calls, logged every 2,000 steps; with E100_OLD_GATE=1 rebuilds _advance_group with
# 0.8.5's gate (no predraft for a context_copy drafter) in place of #5941's. PYTHONPATH=<this dir>.
import inspect, logging, os, sys, textwrap
from omlx.patches.mlx_lm_mtp import fused_batch as fb
log = logging.getLogger("omlx.e100")
NEW = """        and (
            not getattr(drafter, "context_copy", False)
            or not any(
                state.copy_drafts or 0 < bg._tokens_to_commit_boundary(row) <= depth + 1
                for _, row, state in rows
            )
        )
"""
OLD = """        and not getattr(drafter, "context_copy", False)
"""
if os.environ.get("E100_OLD_GATE") == "1":
    src = textwrap.dedent(inspect.getsource(fb._advance_group))
    assert src.count(NEW) == 1, "main's gate not found"
    exec(compile(src.replace(NEW, OLD), "<e100 old gate>", "exec"), fb.__dict__)
    print("E100: 0.8.5's predraft gate restored", file=sys.stderr, flush=True)
n = {"steps": 0, "queued": 0, "refused": 0}
orig_ag, orig_rows = fb._advance_group, fb._predraft_rows
def _advance_group(batch, depth, rows, replacements, *, cache=None):
    if len(rows) > 1:
        n["steps"] += 1
        if n["steps"] % 2000 == 0:
            log.warning("E100 counts %s", dict(n))
    return orig_ag(batch, depth, rows, replacements, cache=cache)
def _predraft_rows(*a, **k):
    ok = orig_rows(*a, **k); n["queued" if ok else "refused"] += 1; return ok
fb._advance_group, fb._predraft_rows = _advance_group, _predraft_rows
print("E100 probe on", file=sys.stderr, flush=True)
