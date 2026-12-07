#!/usr/bin/env python3
"""INKLING_DRAFT_HOST: one sampled batched predraft per request count with the switch off and on (each in its own
process, same seeds): every request's drafts and sparse q must be bit-identical.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_drafthost.py [B ...]        (default 8 16 32)
"""
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
BS = [int(b) for b in sys.argv[1:]] or [8, 16, 32]
OUT = os.environ.get("TEST_OUT")

if not OUT:
    import tempfile
    d = tempfile.mkdtemp(prefix="drafthost-")
    for arm in ("off", "on"):
        env = dict(os.environ, TEST_OUT=f"{d}/{arm}.npz")
        env.pop("INKLING_DRAFT_HOST", None)
        if arm == "on":
            env["INKLING_DRAFT_HOST"] = "1"
        subprocess.run([sys.executable, "-I", __file__, *map(str, BS)], env=env, check=True)
    a, b = np.load(f"{d}/off.npz"), np.load(f"{d}/on.npz")
    bad = 0
    for k in a.files:
        same = a[k].shape == b[k].shape and np.array_equal(a[k], b[k])
        bad += not same
        if not same:
            print(f"{k}: differs {a[k].shape} vs {b[k].shape}")
    print(f"{len(a.files)} arrays compared, {bad} differ")
    print("PASS" if bad == 0 and len(a.files) else "FAIL")
    sys.exit(0 if bad == 0 else 1)

import mlx.core as mx  # noqa: E402
sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
import random  # noqa: E402

_rng = random.Random(1234)
os.urandom = lambda n: bytes(_rng.getrandbits(8) for _ in range(n))   # same seeds in both arms
import bpredraft  # noqa: E402
import decode_bench as db  # noqa: E402
import draft_bench  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from omlx.patches.inkling2.dspark import load_inkling2_dspark_drafter  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
draft_bench.activate_draft(os.environ["INKLING_DRAFT"])
import draftvec  # noqa: E402
draftvec.install()
import draftbatch  # noqa: E402
draftbatch.install()


class _Sampler:
    top_p, temp, top_k, min_p, xtc_probability = 0.95, 1.0, 0, 0.0, 0.0
    _fn = staticmethod(make_sampler(temp=1.0, top_p=0.95))

    def __call__(self, lp):
        return self._fn(lp)


SAMPLER = _Sampler()
bg._resolve_draft_sampler = lambda row_batch, state: SAMPLER
K, CTX = 2, 500
drafter = load_inkling2_dspark_drafter(db.MODEL, model, depth=K, fixed=True)
TEXTS = ["NOTES.md", "moe.py", "postmix.py", "preproj.py", "attnfuse.py", "head2.py", "fullproj.py", "loopmix.py"]
out = {}
for B in BS:
    states, caps, ids, start = [], [], [], []
    for b in range(B):
        t = tok.encode((HERE / TEXTS[b % len(TEXTS)]).read_text())[(b // len(TEXTS)) * 997:]
        while len(t) < CTX + 37 * b + K + 9:
            t = t + t
        t = t[:CTX + 37 * b + K + 9]
        res = bg._call_backbone_captured(model, mx.array([t]), make_prompt_cache(model),
                                         capture_layer_ids=drafter.target_layer_ids)
        mx.eval(res[3])
        caps.append(res[3]); ids.append(t); start.append(CTX + 37 * b)
        st = types.SimpleNamespace(uid=1000 * B + b, draft_sampler=SAMPLER, depth=K, controller=None, stats=None,
                                   drafts=None, draft_accept_lps=None)
        states.append(st)
        drafter.seed(st.uid, [c[:, :start[b]] for c in caps[b]])
    drafter.draft([(None, s, None, mx.array([ids[b][start[b] - 1]]), None) for b, s in enumerate(states)])
    mx.eval([s.drafts for s in states])
    captured = [mx.concatenate([caps[b][li][:, start[b]:start[b] + K + 1] for b in range(B)], axis=0)
                for li in range(len(caps[0]))]
    counts = mx.array([1 + b % (K + 1) for b in range(B)], dtype=mx.int32)
    anchors = mx.array([ids[b][start[b] + 1] for b in range(B)], dtype=mx.int32)
    pre, why = bpredraft._queue(drafter, [(b, None, s) for b, s in enumerate(states)], captured, counts, anchors, False)
    assert pre is not None, why
    for b, (tokens, q) in enumerate(pre.proposals):
        n = drafter._proposal_count(states[b])
        t = mx.concatenate(tokens[:n]) if isinstance(tokens, list) else tokens
        qi, ql = q[:n].ids, q[:n].logq
        mx.eval(t, qi, ql)
        out[f"B{B}_r{b}_tok"] = np.array(t.reshape(-1))
        out[f"B{B}_r{b}_ids"] = np.array(qi)
        out[f"B{B}_r{b}_lq"] = np.array(ql.astype(mx.float32))
    out[f"B{B}_pos"] = np.array(pre.pos)
    drafter._predraft = None
    drafter.release([s.uid for s in states])
np.savez(OUT, **out)
