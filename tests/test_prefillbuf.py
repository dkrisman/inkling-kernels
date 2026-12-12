#!/usr/bin/env python3
"""prefillbuf (INKLING_PREFILL_BUF_MB): a prompt prefilled per visit under MLX's own command-buffer cap gives the
logits it gives without the switch, and the following decode steps too.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_prefillbuf.py [TOKENS] [--kernels LIST]      (default: $LIVE_KERNELS; --kernels "" for oMLX alone)

The prompt (this repository's sources, TOKENS tokens, default 9,000) is prefilled in 2,048-token chunks on a fresh
cache, the way oMLX's scheduler does it (the cache state evaluated after every chunk), then eight greedy single-token
steps. Three passes in one process under the raised caps (600 MB, 1,000 operations): a warm-up, the switch off, the
switch on. Passes if every logit of the last chunk's final position and of the eight steps is bit-identical, and
every visit of every chunk was evaluated under the cap. Time and MLX's peak memory per pass are printed for
information (one process, one order: not a measurement).
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "600")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "1000")
os.environ["INKLING_PREFILL_BUF_MB"] = os.environ.get("INKLING_PREFILL_BUF_MB") or "50"

import mlx.core as mx  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import decode_bench as db  # noqa: E402
import prefillbuf  # noqa: E402

args = sys.argv[1:]
kernels = args.pop(args.index("--kernels") + 1) if "--kernels" in args else os.environ.get("LIVE_KERNELS", "")
args = [a for a in args if a != "--kernels"]
TOKENS, CHUNK, STEPS = int(args[0]) if args else 9000, 2048, 8

model, tok = db.load()
if kernels:
    db.install_kernels(model, kernels)
text = "".join((HERE / f).read_text() for f in ("moe.py", "postmix.py", "attnfuse.py", "loopmix.py"))
ids = tok.encode(text)[:TOKENS]
assert len(ids) == TOKENS, f"the sources give only {len(ids)} tokens"


def run():
    cache = model.make_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    x = mx.array([ids])
    out = None
    for a in range(0, TOKENS, CHUNK):
        out = model(x[:, a:a + CHUNK], cache=cache)
        mx.eval([c.state for c in cache])
    logits = [out[:, -1]]
    mx.eval(logits[0])
    t1 = time.perf_counter()
    for _ in range(STEPS):
        nxt = mx.argmax(logits[-1], axis=-1)[:, None]
        logits.append(model(nxt, cache=cache)[:, -1])
        mx.eval(logits[-1])
    return mx.stack(logits), t1 - t0, mx.get_peak_memory() / 2**30


run()
off, t_off, p_off = run()
prefillbuf.activate()
on, t_on, p_on = run()
chunks = -(-TOKENS // CHUNK)
same = bool(mx.all(off == on).item())
dmax = float(mx.max(mx.abs(mx.maximum(off.astype(mx.float32), -1e4) - mx.maximum(on.astype(mx.float32), -1e4))).item())   # masked (-inf) entries
print(f"{TOKENS} tokens in {chunks} chunks{', kernels ' + kernels if kernels else ''}: logits identical {same} (max |difference| {dmax:.3g}); "
      f"forwards under the cap {prefillbuf.STATS['forwards']}, visits evaluated {prefillbuf.STATS['evals']}")
print(f"  for information: prefill {t_off:.2f} s off, {t_on:.2f} s on; MLX peak {p_off:.1f} GB off, {p_on:.1f} GB on")
ok = same and prefillbuf.STATS["forwards"] == chunks and prefillbuf.STATS["evals"] >= chunks * 2 \
    and prefillbuf.STATS["evals"] % chunks == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
