"""Expert reuse in real wide verify blocks: distinct experts and rows per expert per MoE visit.

  $OMLX_PY -I tools/route_probe.py [text file] [rows,rows,...]
"""
import collections, os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
import decode_bench as db

KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"
TEXT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(bench_dir(), "fixtures", "weather_app.py")
ROWS = [int(r) for r in (sys.argv[2] if len(sys.argv) > 2 else "3,8,16").split(",")]

mx.disable_compile()
model, tok = db.load()
db.install_kernels(model, KERNELS)
import moe
SEEN = []
for name in ("fused_experts_conv", "fused_experts"):
    f = getattr(moe, name)
    def g(experts, x, inds, *a, _f=f, **k):
        SEEN.append(inds)
        return _f(experts, x, inds, *a, **k)
    setattr(moe, name, g)
import postmix  # noqa
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
toks = tok.encode(open(TEXT).read())
print("tokens", len(toks))
for rows in ROWS:
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:256]]), cache=cache))
    dist, per, top = [], collections.Counter(), []
    p = 256
    nblk = 0
    while p + rows <= len(toks) and nblk < 40:
        SEEN.clear()
        out = bg._call_backbone_captured(model, mx.array([toks[p:p + rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out, *SEEN)
        for s in SEEN:
            if s.ndim < 2 or s.shape[0] != rows:
                continue
            e = s.tolist()
            c = collections.Counter(x for r in e for x in r)
            dist.append(len(c))
            top.append(max(c.values()))
            for v in c.values():
                per[v] += 1
        p += rows
        nblk += 1
    slots = rows * 8
    tot = sum(per.values())
    print(f"rows {rows}: visits {len(dist)}, slots {slots}, distinct mean {st.mean(dist):.1f} "
          f"(min {min(dist)}, max {max(dist)}), slots/distinct {slots / st.mean(dist):.2f}, max rows on one expert mean {st.mean(top):.1f}")
    print("   experts by rows routed:", ", ".join(f"{k}:{100 * per[k] / tot:.0f}%" for k in sorted(per)))
