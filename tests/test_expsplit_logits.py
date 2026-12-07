#!/usr/bin/env python3
"""Split-K experts or split-K FP32 row matmuls (TEST_SWITCH=INKLING_ROWMM_SPLITK) in oMLX's batched verify
forward: how far the logits move, against the drift that batching already causes.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_expsplit_logits.py [B ...]        (default 12 16 24 32)

B real texts (this repo's sources, 1,024-token prompts) are verified 3 rows at a time, teacher-forced, for STEPS
blocks, three ways:
  single   each request alone on its own cache (the hook's kernels; what production runs below 12 requests)
  stock    one [B, 3] forward on the merged cache (oMLX's batched path, expert pad, shared-tile attention)
  split    the same with the split-K experts
For each pair of arms and every row: top-1 agreement, max |logit difference|, mean KL(p_a || p_b) at
temperature 1. Split-K passes if split vs stock moves no more than stock vs single already does.

Each arm runs in its own process (TEST_ARM=stock | split; logits saved as BF16 under TEST_DIR): oMLX traces the
batched forward once per shape, so switching the kernel inside one process would replay the first arm's graph.
"""
import os
import sys
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402

ARM = os.environ.get("TEST_ARM")
# TEST_SWITCH: the switch the "split" arm turns on (INKLING_ROWMM_SPLITK, the other production switches as set)
SWITCH, _, SWITCH_VAL = os.environ.get("TEST_SWITCH", "INKLING_EXPERT_SPLITK").partition("=")   # NAME or NAME=VALUE
MOD = {"INKLING_EXPERT_SPLITK": "expsplit", "INKLING_ROWMM_SPLITK": "rowsplit", "INKLING_PROJ_FUSE": "projfuse",
       "INKLING_BATCH_ATTN_FULL_CHUNK": "batchattn", "INKLING_ROWMM_KERNEL": "rowsplit", "INKLING_PROJ_WIDE": "projfuse"}[SWITCH]
# the STATS counter that only the switched arm moves (the row-matmul and wide-projection switches, reuse modules the base arm also runs)
KEY = {"INKLING_ROWMM_KERNEL": "kernel", "INKLING_PROJ_WIDE": "wide"}.get(SWITCH, "calls")
BS = [int(b) for b in sys.argv[1:]] or [12, 16, 24, 32]
CTX, R, STEPS = 1024, 3, int(os.environ.get("TEST_STEPS", "6"))
TEXTS = ["NOTES.md", "moe.py", "postmix.py", "preproj.py", "attnfuse.py", "head2.py", "fullproj.py", "loopmix.py"]
DIR = Path(os.environ.get("TEST_DIR", "/tmp/test_expsplit_logits"))

if not ARM:
    import subprocess
    DIR.mkdir(parents=True, exist_ok=True)
    for arm in (() if os.environ.get("TEST_COMPARE_ONLY") else ("stock", "split")):
        env = dict(os.environ, TEST_ARM=arm, TEST_DIR=str(DIR))
        env.pop(SWITCH, None)
        if arm == "split":
            env[SWITCH] = SWITCH_VAL or "1"
        subprocess.run([sys.executable, "-I", __file__, *map(str, BS)], env=env, check=True)

    def stats(a, b):
        la, lb = a.reshape(-1, a.shape[-1]).astype(mx.float32), b.reshape(-1, b.shape[-1]).astype(mx.float32)
        la, lb = mx.maximum(la, -1e4), mx.maximum(lb, -1e4)          # masked (-inf) vocabulary entries
        top = mx.mean(la.argmax(-1) == lb.argmax(-1))
        dmax = mx.max(mx.abs(la - lb))
        lpa = la - mx.logsumexp(la, axis=-1, keepdims=True)
        lpb = lb - mx.logsumexp(lb, axis=-1, keepdims=True)
        kl = mx.mean(mx.sum(mx.exp(lpa) * (lpa - lpb), axis=-1))
        mx.eval(top, dmax, kl)
        return float(top.item()), float(dmax.item()), float(kl.item())

    bad = 0
    for B in BS:
        st = mx.load(str(DIR / f"stock-{B}.safetensors"))
        sp = mx.load(str(DIR / f"split-{B}.safetensors"))
        acc = {k: [] for k in ("stock~single", "split~single", "split~stock")}
        for s in range(STEPS):
            one, a, b = st[f"single{s}"], st[f"batch{s}"], sp[f"batch{s}"]
            acc["stock~single"].append(stats(a, one))
            acc["split~single"].append(stats(b, one))
            acc["split~stock"].append(stats(b, a))
        line = f"{B} requests x {STEPS} blocks x {R} rows:"
        agg = {}
        for k, v in acc.items():
            agg[k] = (sum(x[0] for x in v) / len(v), max(x[1] for x in v), sum(x[2] for x in v) / len(v))
            line += f"\n  {k:13s} top-1 agree {agg[k][0]:.2%}, max |dlogit| {agg[k][1]:.3f}, mean KL {agg[k][2]:.2e}"
        ok = (agg["split~stock"][2] <= 1.5 * agg["stock~single"][2]
              and agg["split~single"][2] <= 1.5 * agg["stock~single"][2])
        bad += not ok
        print(line + ("" if ok else "\n  <-- FAIL"), flush=True)
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(0 if bad == 0 else 1)

os.environ.setdefault("INKLING_EXPERT_PAD", "300")
os.environ.setdefault("INKLING_BATCH_KERNELS", "attn")
import batchkern  # noqa: E402
import exppad  # noqa: E402
import expsplit  # noqa: E402
import rowsplit  # noqa: E402
import projfuse  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
exppad.install()
batchkern.install()
expsplit.install()
rowsplit.install()
projfuse.install()
STATS = __import__(MOD).STATS



def text(b):
    t = tok.encode((HERE / TEXTS[b % len(TEXTS)]).read_text())
    off = (b // len(TEXTS)) * 997
    need = CTX + R * STEPS + off
    while len(t) < need:
        t = t + t
    return t[off:off + CTX + R * STEPS]


def fresh(ids):
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([ids[:CTX]]), cache=cache), [c.state for c in cache if hasattr(c, "state")])
    return cache


def verify(blk, cache):
    return bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]


def merged(caches):
    m = [type(caches[0][j]).merge([c[j] for c in caches]) for j in range(len(caches[0]))]
    return model.restore_cache(m) if hasattr(model, "restore_cache") else m


def moved():
    # expsplit counts each of its paths (per-matmul calls, the fused block under INKLING_EXPERT_SPLITK_FUSE, routed
    # blocks); the fused block is production's, so "calls" alone stays still there
    return sum(STATS[k] for k in ("calls", "fused", "routed")) if MOD == "expsplit" else STATS[KEY]


for B in BS:
    ids = [text(b) for b in range(B)]
    singles = [fresh(t) for t in ids] if ARM == "stock" else None
    m = merged([fresh(t) for t in ids])
    out = {}
    calls = moved()
    for s in range(STEPS):
        blks = [mx.array([t[CTX + R * s: CTX + R * (s + 1)]]) for t in ids]
        out[f"batch{s}"] = verify(mx.concatenate(blks, axis=0), m).astype(mx.bfloat16)
        if singles:
            out[f"single{s}"] = mx.concatenate([verify(b, c) for b, c in zip(blks, singles)], axis=0).astype(mx.bfloat16)
        mx.eval(out)
    assert (moved() > calls) == (ARM == "split"), f"{MOD} ran in the wrong arm"
    mx.save_safetensors(str(DIR / f"{ARM}-{B}.safetensors"), out)
    print(f"{ARM}: {B} requests saved; {MOD} {KEY} {moved() - calls}", flush=True)
    del singles, m, out
    mx.clear_cache()
