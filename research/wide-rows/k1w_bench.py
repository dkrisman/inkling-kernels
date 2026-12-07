"""K1W (moe_dd.k1) at real wide-block routing: launched as live (rows*8 expert slots x NB threadgroups)
vs a grid sized to the visit's distinct experts. Chained over 48 visits, marginal time per visit.
  $OMLX_PY -I research/wide-rows/k1w_bench.py [--rows 12]
"""
import argparse, os, statistics as st, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
import mlx.core as mx
import decode_bench as db
import moe, moe_dd

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=12)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--iters", type=int, default=15)
a = ap.parse_args()
model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
LOG = []
_orig = moe.fused_experts_conv


def _spy(experts, x, inds, *a, **k):
    LOG.append((experts, x, inds))
    return _orig(experts, x, inds, *a, **k)


moe.fused_experts_conv = _spy
mx.disable_compile()   # the layer stages are compiled; captured arrays must be real
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg

toks = tok.encode(open(os.path.join(HERE, "NOTES.md")).read())
cache = make_prompt_cache(model)
mx.eval(model(mx.array([toks[:1024]]), cache=cache))
blocks, p = [], 1024
for _ in range(a.steps):
    LOG.clear()
    y = bg._call_backbone_captured(model, mx.array([toks[p:p + a.rows]]), cache, n_confirmed=a.rows, capture_layer_ids=None)[0]
    mx.eval(y, *[t for v in LOG for t in v[1:]])
    blocks.append([(type("V", (), {"experts": e})(), x, i, None) for (e, x, i) in LOG])
    p += a.rows
moe.fused_experts_conv = _orig
mx.enable_compile()
mx.synchronize(); mx.clear_cache()


ND = {}


def chain(vis, ndmode):
    y = None
    for (m, x, i, w) in vis:
        if y is not None:
            x = x + (y.reshape(-1)[:1] * 0).astype(x.dtype)
        y = moe_dd.k1(m.experts, x, i, nd=ND[id(i)] if ndmode else None)
    return y


def timed(fn, reps):
    mx.eval(fn()); mx.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t) / reps


COMBOS = [tuple(int(v) for v in c.split(":")) for c in os.environ.get("COMBOS", "1:4,2:4").split(",")]   # UX:RC
for b, vis in enumerate(blocks[:a.steps]):
    dist = [len(set(i.reshape(-1).tolist())) for (_, _, i, _) in vis]
    ND.update({id(i): d for (_, _, i, _), d in zip(vis, dist)})
    moe_dd.K1_UX, moe_dd.K1_RC = 1, 4
    ref = chain(vis, False)
    mx.eval(ref)
    res, same = {}, {}
    for ux in COMBOS:
        moe_dd.K1_UX, moe_dd.K1_RC = ux
        y = chain(vis, False); mx.eval(y)
        same[ux] = bool(mx.array_equal(y, ref).item())
        ts = [timed(lambda: chain(vis, False), 1) for _ in range(a.iters)]
        res[ux] = st.median(ts) / len(vis) * 1e6
    print(f"block {b}: distinct {st.mean(dist):.1f}, us/visit " + ", ".join(
        f"UX:RC={u[0]}:{u[1]} {res[u]:.1f}{'' if same[u] else ' DIFFERS'}" for u in res))
    mx.synchronize(); mx.clear_cache()
print(f"AGXResource {os.popen('ioclasscount AGXResource').read().split()[-1]}")
