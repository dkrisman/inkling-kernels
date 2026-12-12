#!/usr/bin/env python3
"""kvcore: what a full-attention visit of a verify block costs inside the model, dense against packed.

decode_long.py's setup (one prefilled cache, verify blocks through oMLX's wrapper) with two measurements per arm:
  - the block as it runs (one evaluation at the end), ms;
  - the block with every full-attention visit timed on its own: everything before the visit is evaluated, then the
    visit and the cache it wrote, in two steps for the packed cache (the append, then the attention). This stops
    the pipeline at each visit, so the parts do not add up to the unsynced block; they say where a visit's time is.
  - the block with the visit cut down (--ablate): the attention replaced by zeros while the cache is still written
    ("cache write only"), and the cache write replaced by its bookkeeping too ("nothing"). The model then computes
    garbage, but the same kernels run on the same shapes, so the differences are what the visit's two halves cost
    as the block really runs.
The same cache is then packed in place and measured again.

  source tools/live_env.sh; $OMLX_PY -I research/kvcore/visit_cost.py --ctx 33000 [--rows 3] [--steps 60]
        [--kernels ${LIVE_KERNELS%,kvpack}]
"""
import argparse
import os
import statistics as st
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root)]
import mlx.core as mx  # noqa: E402

import decode_bench as db  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=33000)
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--profile", default="fit4")
ap.add_argument("--ablate", action="store_true")
ap.add_argument("--packed-only", action="store_true")
ap.add_argument("--kernels", default=os.environ.get("LIVE_KERNELS", "").replace(",kvpack", ""))
a = ap.parse_args()
model, tok = db.load()
db.install_kernels(model, a.kernels)
import kvattn  # noqa: E402
import kvcore  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

kvattn.install(model)
cache = kvcore.wrap(make_prompt_cache(model), a.profile, pack_min=1 << 60, tail=1024, mirror=False)
pks = [c for c in cache if type(c) is kvcore.PackedKV]
mx.set_cache_limit(8 << 30)
print(f"host load {os.getloadavg()[0]:.2f}; kernels {a.kernels or '(none)'}; {len(pks)} full-attention visits; "
      f"buffer limits {os.environ.get('MLX_MAX_OPS_PER_BUFFER', 'default')} ops / {os.environ.get('MLX_MAX_MB_PER_BUFFER', 'default')} MB", flush=True)
for s0 in range(0, a.ctx, 2048):
    mx.eval(model(mx.array([[(i * 7919) % 50000 + 100 for i in range(s0, min(s0 + 2048, a.ctx))]]), cache=cache))
mx.clear_cache()
text = tok.encode(open(root / "NOTES.md").read())
at = [0]
PROBE = [False]
MODE = ["all"]          # all | write (the cache write, zeros for the attention) | none (bookkeeping, zeros)
T = {"append": [], "attention": [], "visit": []}
attend_now = M.Inkling2Attention.attend
append_now = kvcore.PackedKV.append


def held(kv):
    if type(kv) is kvcore.PackedKV and kv.packed:
        return [x for x in (kv.tk, kv.tv, kv.pk, kv.pv) if x is not None]
    return [x for x in (getattr(kv, "keys", None), getattr(kv, "values", None)) if x is not None]


def attend(self, q, k, v, rel, sink, kv, state=None):
    if kv is not None and not self.window and MODE[0] != "all":
        n = k.shape[2]
        packed = type(kv) is kvcore.PackedKV and kv.packed
        if MODE[0] == "write":
            kv.append(k, v) if packed else kv.update_and_fetch(k, v)
        elif packed and kv.T + n <= kv.tk.shape[2]:
            kv.T += n
            kv.offset += n
        elif not packed and kv.keys is not None and kv.offset + n <= kv.keys.shape[2]:
            kv.offset += n
        else:                                   # no room left in the buffer: this visit writes for real
            kv.append(k, v) if packed else kv.update_and_fetch(k, v)
        return mx.zeros(q.shape, q.dtype)
    if not PROBE[0] or kv is None or self.window:
        return attend_now(self, q, k, v, rel, sink, kv, state)
    mx.eval(q, k, v, rel, sink, *held(kv))
    t0 = time.perf_counter()
    mark = [None]

    def append(c, keys, values):
        r = append_now(c, keys, values)
        mx.eval(*held(c))
        mark[0] = time.perf_counter()
        return r

    kvcore.PackedKV.append = append
    try:
        out = attend_now(self, q, k, v, rel, sink, kv, state)
    finally:
        kvcore.PackedKV.append = append_now
    mx.eval(out, *held(kv))
    t1 = time.perf_counter()
    if mark[0] is not None:
        T["append"].append(mark[0] - t0)
        T["attention"].append(t1 - mark[0])
    T["visit"].append(t1 - t0)
    return out


M.Inkling2Attention.attend = attend


def blocks(steps, probe):
    PROBE[0] = probe
    for key in T:
        T[key].clear()
    ts = []
    for s in range(steps + 4):
        blk = mx.array([text[at[0]:at[0] + a.rows]])
        at[0] += a.rows
        if s == 4:
            for key in T:
                T[key].clear()
        t = time.perf_counter()
        mx.eval(bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0])
        if s >= 4:
            ts.append(time.perf_counter() - t)
    PROBE[0] = False
    return 1000 * st.median(ts)


def report(name):
    plain = blocks(a.steps, False)
    again = blocks(a.steps, False)
    probed = blocks(a.steps, True)
    per = {key: 1000 * st.median(v) for key, v in T.items() if v}
    n = len(T["visit"]) / a.steps
    parts = ", ".join(f"{key} {per[key]:.3f}" for key in ("visit", "append", "attention") if key in per)
    print(f"{name:10s} context {pks[0].offset}: block {plain:.2f} ms (again {again:.2f}); with each visit timed apart {probed:.2f} ms, "
          f"{n:.0f} visits per block, median ms per visit: {parts}; the 8 visits together {8 * per['visit']:.2f} ms", flush=True)


def ablate(name):
    out = []
    for mode in ("all", "write", "none", "all", "write", "none"):
        MODE[0] = mode
        out.append(blocks(a.steps, False))
    MODE[0] = "all"
    full, write, none = [(out[i] + out[i + 3]) / 2 for i in range(3)]
    print(f"{name:10s} context {pks[0].offset}: block {out[0]:.2f} / {out[3]:.2f} ms; cache write only {out[1]:.2f} / {out[4]:.2f}; nothing "
          f"{out[2]:.2f} / {out[5]:.2f}. So per block: the attention {full - write:.2f} ms, the cache write {write - none:.2f} ms, "
          f"the rest of the model {none:.2f} ms", flush=True)


if not a.packed_only:
    report("dense")
    if a.ablate:
        ablate("dense")
kc, vc = kvcore.profile(a.profile)
for c in pks:
    c.kc, c.vc, c.pack_min = kc, vc, 0
    c.flush()
if not a.packed_only:
    report("packed")
if a.ablate:
    ablate("packed")
print(f"    (P {pks[0].P}, tail {pks[0].T}, block {pks[0].block})", flush=True)
