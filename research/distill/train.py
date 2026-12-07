#!/usr/bin/env python3
"""Distil the DSpark drafter on data from gen_capture.py (research/distill/PLAN.md, phase D3).

usage: train.py DATADIR OUTDIR [--steps N] [--lr 1e-5] [--anchors 48] [--eval-every 200]
                [--init mtp.safetensors] [--overfit]

Each step takes one training sequence, samples up to --anchors anchor positions in its completion and
runs dspark_train.DraftTrainer.forward on them. Loss (--loss): sum over draft positions j = 1..3 of
w_j * KL(p_j || q_j) (kl), or of the total variation 1 - sum_v min(p_j, q_j) (tv; one minus the
expected acceptance), or tv + 0.1 KL (mix), with p_j the target's next-token distribution at that position (top-64,
renormalized after oMLX's top-p 0.95 rule, the distribution acceptance compares against) and q_j the
drafter's, log-softmaxed over S = the 32k drafter shortlist plus every teacher token of the step.
Master weights in float32 (bf16 would round updates of this size away); the target's LM head and
embedding stay frozen. Evaluation on held-out sequences: mean expected acceptance sum_v min(p_j, q_j)
per position (teacher-forced prefix, q unfiltered over S), and the loss. Checkpoints are written
as bf16 in the Intuit file's layout (OUTDIR/step-N/mtp.safetensors), loadable by draftw.py.
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

import decode_bench as db  # noqa: E402
import gpuguard  # noqa: E402
from dspark_train import DraftTrainer  # noqa: E402

W_INTUIT = os.path.expanduser("~/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors")
SHORTLIST = REPO / "data" / "draft-shortlist-32768.npy"
K = 3
WPOS = [1.0, 0.6, 0.35]


def load_seq(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    taps = mx.array(z["taps"]).view(mx.bfloat16)
    return dict(tokens=mx.array(z["tokens"]), n=int(z["n_prompt"]), taps=taps,
                top_ids=z["top_ids"], top_lp=z["top_lp"].astype(np.float32), meta=meta, T=len(z["tokens"]))


def teacher(top_lp, top_p=0.95):
    """oMLX's top-p rule on the top-64 (sorted desc): keep tokens whose preceding mass < top_p."""
    order = np.argsort(-top_lp, axis=-1)
    lp = np.take_along_axis(top_lp, order, axis=-1)
    p = np.exp(lp)
    p = p / p.sum(-1, keepdims=True)
    keep = (np.cumsum(p, -1) - p) < top_p
    pf = np.where(keep, p, 0.0)
    pf = pf / pf.sum(-1, keepdims=True)
    out = np.zeros_like(pf)
    np.put_along_axis(out, order, pf, axis=-1)
    return out


def batch_for(seq, anchors_n, rng):
    """Anchor positions p (completion tokens with 3 targets after them) and their teacher rows."""
    n, T = seq["n"], seq["T"]
    cand = list(range(max(n, 1), T - K))
    if not cand:
        return None
    anchors = sorted(rng.sample(cand, min(anchors_n, len(cand))))
    # top_*[i] is the distribution of tokens[n + i]: draft j of anchor p predicts tokens[p + 1 + j]
    idx = np.array([[p + 1 + j - n for j in range(K)] for p in anchors])
    t_ids = seq["top_ids"][idx]                                   # [nA, K, 64]
    t_p = teacher(seq["top_lp"][idx])                             # [nA, K, 64]
    return anchors, t_ids, t_p


LOSS = "kl"          # set from --loss: kl | tv | mix (tv + 0.1 kl)


def loss_fn(model, trainer, seq, anchors, t_ids, t_p, short):
    rows_np = np.union1d(short, t_ids.reshape(-1))
    rows = mx.array(rows_np.astype(np.int32))
    logits = trainer.forward(seq["taps"], seq["tokens"], anchors, K=K, rows=rows)   # [nA, K, |S|]
    lq = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    pos = np.searchsorted(rows_np, t_ids)                         # teacher ids -> columns of S
    lq_t = mx.take_along_axis(lq, mx.array(pos.astype(np.int32)), axis=-1)            # [nA, K, 64]
    p = mx.array(t_p)
    kl = mx.sum(p * (mx.log(mx.maximum(p, 1e-30)) - lq_t), axis=-1)                    # [nA, K]
    # total variation = 1 - expected acceptance sum_v min(p, q): the quantity speculative sampling accepts
    tv = 1.0 - mx.sum(mx.minimum(p, mx.exp(lq_t)), axis=-1)                              # [nA, K]
    per = {"kl": kl, "tv": tv, "mix": tv + 0.1 * kl}[LOSS]
    w = mx.array(WPOS[:K])
    return mx.mean(per * w), (kl, lq_t, p)


def accept(lq_t, p):
    """Expected acceptance sum_v min(p, q) over the teacher's support (q from the student's S-softmax)."""
    return mx.sum(mx.minimum(p, mx.exp(lq_t)), axis=-1)            # [nA, K]


def save_bf16(model, path):
    flat = dict(tree_flatten(model.parameters()))
    keep = {k: v.astype(mx.bfloat16) for k, v in flat.items() if not k.startswith("markov_head._")}
    ref = mx.load(W_INTUIT)
    missing = set(ref) - set(keep)
    extra = set(keep) - set(ref)
    assert not missing and not extra, (sorted(missing)[:5], sorted(extra)[:5])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mx.save_safetensors(path, keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="data directory, or several joined by commas (held-out from all)")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--anchors", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-seqs", type=int, default=40)
    ap.add_argument("--init", default=W_INTUIT)
    ap.add_argument("--overfit", action="store_true", help="train and evaluate on the same few sequences")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", default="kl", choices=["kl", "tv", "mix"])
    ap.add_argument("--wpos", default="", help="loss weights of draft positions 1-3, e.g. 1,0.3,0.15")
    ap.add_argument("--qat", action="store_true", help="train through the production quantization (4-bit layers, head4)")
    ap.add_argument("--eval-dir", default="", help="held-out sequences only from this directory (default: all)")
    a = ap.parse_args()
    global LOSS, WPOS
    LOSS = a.loss
    if a.wpos:
        WPOS = [float(x) for x in a.wpos.split(",")]
    rng = random.Random(a.seed)
    files = sorted(f for d in a.data.split(",") for f in glob.glob(os.path.join(os.path.expanduser(d), "*.npz")))
    metas = [json.loads(str(np.load(f)["meta"])) for f in files]
    train = [f for f, m in zip(files, metas) if m.get("split", "train") == "train"]
    held = [f for f, m in zip(files, metas) if m.get("split") == "heldout"
            and (not a.eval_dir or os.path.dirname(f) == os.path.expanduser(a.eval_dir).rstrip("/"))]
    if a.overfit:
        train = held = files[:4]
    print(f"{len(train)} training, {len(held)} held-out sequences", flush=True)

    target, tok = db.load()
    import json as _j
    from omlx.patches.inkling2 import dspark as DS
    cfg = DS.Inkling2DSparkConfig.from_target_config(_j.loads((Path(db.MODEL) / "config.json").read_text()))
    model = DS.Inkling2DSparkModel(cfg)
    model.load_weights(list(mx.load(a.init).items()), strict=True)
    model.bind(target)
    model.set_dtype(mx.float32)                                 # float32 master weights
    target.freeze()
    trainer = DraftTrainer(model, target)
    if a.qat:
        print(f"qat: {trainer.enable_qat()} draft-layer Linears fake-quantized to 4 bits, base logits via head4", flush=True)
    print(f"loss {LOSS}, position weights {WPOS}", flush=True)
    short = np.unique(np.load(SHORTLIST).astype(np.int64))
    mx.eval(model.parameters())

    sched = optim.join_schedules([optim.linear_schedule(0.0, a.lr, a.warmup),
                                  optim.cosine_decay(a.lr, max(1, a.steps - a.warmup), a.lr * 0.1)], [a.warmup])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    vg = nn.value_and_grad(model, lambda mdl, *x: loss_fn(mdl, trainer, *x)[0])

    def evaluate(n_seq):
        accs, losses = [], []
        for f in held[:n_seq]:
            seq = load_seq(f)
            b = batch_for(seq, 64, random.Random(1))
            if b is None:
                continue
            l, (kl, lq_t, p) = loss_fn(model, trainer, seq, *b, short)
            accs.append(np.array(accept(lq_t, p)))
            losses.append(l.item())
            del l, kl, lq_t, p
            gpuguard.settle()
        acc = np.concatenate(accs, 0).mean(0)
        return float(np.mean(losses)), acc

    log = open(os.path.join(a.out, "train.log"), "a") if os.makedirs(a.out, exist_ok=True) is None else None
    l0, acc0 = evaluate(a.eval_seqs)
    msg = f"step 0: held-out loss {l0:.4f}, acceptance per position {np.round(acc0, 4).tolist()}"
    print(msg, flush=True); log.write(msg + "\n"); log.flush()
    t0 = time.time()
    run = []
    for step in range(1, a.steps + 1):
        seq = load_seq(rng.choice(train))
        b = batch_for(seq, a.anchors, rng)
        if b is None:
            continue
        loss, grads = vg(model, seq, *b, short)
        grads = {k: v for k, v in grads.items()} if isinstance(grads, dict) else grads
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        run.append(loss.item())
        del loss, grads, seq
        if step % 10 == 0:                                       # E31: shapes change with every sequence
            gpuguard.settle()
            gpuguard.check(f"step {step}")
        if step % 20 == 0:
            msg = f"step {step}: train loss {np.mean(run[-20:]):.4f}, lr {sched(step).item():.2e}, {(time.time() - t0) / step:.2f} s/step"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            lh, acc = evaluate(a.eval_seqs)
            msg = (f"step {step}: held-out loss {lh:.4f} ({lh - l0:+.4f}), acceptance per position "
                   f"{np.round(acc, 4).tolist()} ({np.round(acc - acc0, 4).tolist()})")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            save_bf16(model, os.path.join(a.out, f"step-{step}", "mtp.safetensors"))


if __name__ == "__main__":
    main()
