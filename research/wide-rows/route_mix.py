"""Distinct experts per MoE visit: one text's R-row blocks vs B texts' blocks taken together.

A shared forward of B requests x R rows reads the union of B requests' experts; one sequence of B*R
rows (fable_bxr's wide1, chaincost) reads one text's. This counts both on real text.
  $OMLX_PY -I research/wide-rows/route_mix.py [--rows 3] [--b 4] [--blocks 30]
"""
import argparse, collections, os, statistics as st, sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
import mlx.core as mx
import decode_bench as db

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--b", type=int, default=4)
ap.add_argument("--blocks", type=int, default=30)
args = ap.parse_args()
TEXTS = ["NOTES.md", "moe.py", "research/wave-beta/SYNTHESIS.md", "postmix.py", "research/distill/PLAN.md",
         "preproj.py", "research/wave-beta/RESEARCH-CARBON.md", "tools/concurrency_bench.py"]
KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"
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
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg


def blocks(text, rows, n):
    """Per block, per visit: the list of expert ids per row."""
    toks = tok.encode(open(os.path.join(HERE, text)).read())
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:1024]]), cache=cache))
    out, p = [], 1024
    for _ in range(n):
        SEEN.clear()
        y = bg._call_backbone_captured(model, mx.array([toks[p:p + rows]]), cache, n_confirmed=rows,
                                       capture_layer_ids=None)[0]
        mx.eval(y, *SEEN)
        out.append([s.tolist() for s in SEEN if s.ndim == 2 and s.shape[0] == rows])
        p += rows
    mx.synchronize(); mx.clear_cache()
    return out


def summary(label, counts, slots):
    print(f"{label:34s} visits {len(counts):5d}  slots {slots:3d}  distinct mean {st.mean(counts):5.1f} "
          f"(p10 {sorted(counts)[len(counts) // 10]}, p90 {sorted(counts)[9 * len(counts) // 10]})")


R, B, N = args.rows, args.b, args.blocks
per_text = [blocks(t, R, N) for t in TEXTS[:B]]
one = [len({e for r in v for e in r}) for blk in per_text[0] for v in blk]
summary(f"1 text x {R} rows", one, R * 8)
mix = []
for j in range(N):
    for v in range(len(per_text[0][j])):
        mix.append(len({e for t in range(B) for r in per_text[t][j][v] for e in r}))
summary(f"{B} texts x {R} rows (union)", mix, B * R * 8)
wide = blocks(TEXTS[0], B * R, N // 2)
summary(f"1 text x {B * R} rows (wide1)", [len({e for r in v for e in r}) for blk in wide for v in blk], B * R * 8)
print(f"AGXResource {os.popen('ioclasscount AGXResource').read().split()[-1]}")
