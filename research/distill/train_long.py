#!/usr/bin/env python3
"""Train the long-prompt drafter trunk (NOTES E51), after CARBON's wave-gamma train_gate_cal.py.

The routed trunk serves prompts of 1,024+ tokens (draftw.activate_long, INKLING_DSPARK_LONG_WEIGHTS).
Training data: sequences captured on the production stack (recapture.py, gen_capture.py), here the
long-context sequences and the English code-edit corpus (make_code_prompts.py). The Markov head stays
frozen at Intuit's (CARBON: the distilled Markov head carried the overconfidence that the depth gate pays
for), the draft layers train through the production quantization (QAT), and the loss is CARBON's
calibrated mix: w_tv * TV(p, q_top32) + w_kl * KL(p || q) + w_cal * relu(H(p) - 0.05 - H(q_top32))^2.
Held-out sequences: meta split "heldout" in the data directories.

  python3 train_long.py --data DIR[:WEIGHT],... --out OUT [--steps N] [--init CKPT] [--k 3]

--cycle-weights CACHE.npz,... (E111): the TV term of each anchor and draft is weighted by the cycles a unit of
acceptance saves there (research/drafter-085/cycweights.py, from cyclesim.py's per-anchor acceptances of the starting
checkpoint) instead of the fixed per-draft weights; KL and the calibration hinge keep those. Of a data directory with a cache,
training uses only the sequences the cache covers; a directory without one trains unweighted as before. Held-out
evaluation is unweighted either way.
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "research" / "distill"))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

import decode_bench as db
import gpuguard
from dspark_train import DraftTrainer
from train import SHORTLIST, W_INTUIT, load_seq, save_bf16, teacher

K = 3                                   # set from --k (production drafts 3)
WPOS = [1.0, 0.70, 0.45, 0.30]
LOSS_W = (0.55, 0.35, 0.15)             # tv, kl, cal; set from --loss
CYC = None                              # {(set name, file name): [anchors, 3]} from --cycle-weights (E111)


def cycle_weights(path, seq, anchors):
    """[nA, K] cycle weights of these anchors, or None without --cycle-weights."""
    g = None if CYC is None else CYC.get((os.path.basename(os.path.dirname(path)), os.path.basename(path)))
    return None if g is None else g[np.array(anchors) - max(seq["n"], 1)][:, :K]


def batch_for_k(seq, anchors_n, rng):
    n, T = seq["n"], seq["T"]
    cand = list(range(max(n, 1), T - K))
    if not cand:
        return None
    anchors = sorted(rng.sample(cand, min(anchors_n, len(cand))))
    idx = np.array([[p + 1 + j - n for j in range(K)] for p in anchors])
    t_ids = seq["top_ids"][idx]
    t_p = teacher(seq["top_lp"][idx])
    return anchors, t_ids, t_p


def loss_fn(model, trainer, seq, anchors, t_ids, t_p, short, cw=None):
    rows_np = np.union1d(short, t_ids.reshape(-1))
    rows = mx.array(rows_np.astype(np.int32))
    logits = trainer.forward(seq["taps"], seq["tokens"], anchors, K=K, rows=rows)   # [nA, K, |S|]
    lq_full = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    # Top-32 candidate renormalization for TV and H(q) (matching production draftfuse KEEP=32!)
    top32_idx = mx.stop_gradient(mx.argpartition(-logits, 31, axis=-1)[..., :32])
    top32_lg = mx.take_along_axis(logits, top32_idx, axis=-1)
    top32_lq = top32_lg - mx.logsumexp(top32_lg, axis=-1, keepdims=True)
    top32_q = mx.exp(top32_lq)
    hq = -mx.sum(top32_q * top32_lq, axis=-1)                                       # [nA, K]

    # Map teacher ids into S
    pos = mx.array(np.searchsorted(rows_np, t_ids).astype(np.int32))                # [nA, K, 64]
    lq_t = mx.take_along_axis(lq_full, pos, axis=-1)                                # [nA, K, 64]
    # Indicator of whether each teacher token made the student's top-32 (straight-through / exact mask):
    # a token outside top-32 gets q_prod = 0 in production!
    thr32 = mx.stop_gradient(mx.min(top32_lg, axis=-1, keepdims=True))              # [nA, K, 1]
    lg_t = mx.take_along_axis(logits, pos, axis=-1)
    in_top32 = lg_t >= thr32
    lse32 = mx.logsumexp(top32_lg, axis=-1, keepdims=True)
    q_prod_t = mx.where(in_top32, mx.exp(lg_t - lse32), 0.0)

    p = mx.array(t_p)
    hp = -mx.sum(p * mx.where(p > 0, mx.log(mx.maximum(p, 1e-30)), 0.0), axis=-1)   # [nA, K]
    kl = mx.sum(p * (mx.log(mx.maximum(p, 1e-30)) - lq_t), axis=-1)                 # [nA, K]
    tv = 1.0 - mx.sum(mx.minimum(p, q_prod_t), axis=-1)                             # [nA, K]
    # Calibration hinge: penalize student entropy dropping >0.05 nats below teacher entropy
    cal = mx.maximum(hp - 0.05 - hq, 0.0) ** 2

    w = mx.array(WPOS[:K])
    if cw is None:
        per = (LOSS_W[0] * tv + LOSS_W[1] * kl + LOSS_W[2] * cal) * w
    else:
        per = LOSS_W[0] * tv * mx.array(cw) + (LOSS_W[1] * kl + LOSS_W[2] * cal) * w
    return mx.mean(per), (tv, hq, hp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="comma list of DIR or DIR:WEIGHT (integer repeat weight)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--anchors", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-seqs", type=int, default=30, help="held-out sequences per data directory")
    ap.add_argument("--eval-only", action="store_true", help="step-0 evaluation of --init, then exit")
    ap.add_argument("--init", default=W_INTUIT)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--loss", default="0.55,0.35,0.15", help="weights of tv,kl,cal")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cycle-weights", default="", help="comma list of cyclesim.py caches (dense-NAME.npz) of --init")
    a = ap.parse_args()

    global K, LOSS_W, CYC
    if a.cycle_weights:
        sys.path.insert(0, str(REPO / "research" / "drafter-085"))
        import cycweights
        CYC = cycweights.load(a.cycle_weights.split(","))
    cyc_sets = {k[0] for k in CYC} if CYC else set()
    K = a.k
    LOSS_W = tuple(float(x) for x in a.loss.split(","))
    rng = random.Random(a.seed)
    train_pool, held = [], {}
    for spec in a.data.split(","):
        d, _, wt = spec.partition(":")
        name = os.path.basename(os.path.normpath(d))
        held[name] = []
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(d), "*.npz"))):
            if ".tmp" in f:
                continue
            m = json.loads(str(np.load(f)["meta"]))
            if m.get("split") == "heldout":
                held[name].append(f)
            elif CYC is None or name not in cyc_sets or (name, os.path.basename(f)) in CYC:
                train_pool += [f] * int(wt or 1)
    for v in held.values():
        rng.shuffle(v)
    print(f"pool: {len(train_pool)} weighted train entries, held out {({k: len(v) for k, v in held.items()})}; "
          f"K={K} loss={LOSS_W}" + (f"; cycle weights for {len(CYC)} sequences" if CYC else ""), flush=True)

    target, _ = db.load()
    from omlx.patches.inkling2 import dspark as DS
    cfg = DS.Inkling2DSparkConfig.from_target_config(json.loads((Path(db.MODEL) / "config.json").read_text()))
    model = DS.Inkling2DSparkModel(cfg)
    model.load_weights(list(mx.load(a.init).items()), strict=True)
    model.bind(target)
    model.set_dtype(mx.float32)
    target.freeze()
    model.markov_head.freeze()   # preserve Intuit's calibrated Markov RNN head!
    trainer = DraftTrainer(model, target)
    n_qat = trainer.enable_qat()
    print(f"QAT enabled on {n_qat} layers; markov_head frozen; K={K}", flush=True)
    short = np.unique(np.load(SHORTLIST).astype(np.int64))
    mx.eval(model.parameters())

    sched = optim.join_schedules([optim.linear_schedule(0.0, a.lr, a.warmup),
                                  optim.cosine_decay(a.lr, max(1, a.steps - a.warmup), a.lr * 0.1)], [a.warmup])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    vg = nn.value_and_grad(model, lambda mdl, *x: loss_fn(mdl, trainer, *x)[0])

    def evaluate_set(files):
        accs, hqs, hps, losses = [], [], [], []
        for f in files:
            seq = load_seq(f)
            b = batch_for_k(seq, 48, random.Random(1))
            if b is None:
                continue
            l, (tv, hq, hp) = loss_fn(model, trainer, seq, *b, short)
            accs.append(np.array(1.0 - tv))
            hqs.append(np.array(hq))
            hps.append(np.array(hp))
            losses.append(l.item())
            del l, tv, hq, hp, seq
            gpuguard.settle()
        return float(np.mean(losses)), np.concatenate(accs, 0).mean(0), np.concatenate(hqs, 0).mean(0), np.concatenate(hps, 0).mean(0)

    def evaluate():
        """Per data directory: (loss, acc[K], Hq[K], Hp[K]) on its first --eval-seqs held-out sequences."""
        return {k: evaluate_set(v[:a.eval_seqs]) for k, v in held.items() if v}

    def fmt(res, base=None):
        out = []
        for k, (l, acc, hq, hp) in res.items():
            t = f"{k}: loss={l:.4f} acc={np.round(acc, 4).tolist()} mean={acc.mean():.4f} Hq={np.round(hq, 3).tolist()}"
            if base is not None:
                t += f" d_mean={acc.mean() - base[k][1].mean():+.4f}"
            else:
                t += f" Hp={np.round(hp, 3).tolist()}"
            out.append(t)
        return " | ".join(out)

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")
    base = evaluate()
    msg = f"step 0: {fmt(base)}"
    print(msg, flush=True); log.write(msg + "\n"); log.flush()
    if a.eval_only:
        return

    t0 = time.time()
    run = []
    peak = (0.0, 0)
    for step in range(1, a.steps + 1):
        path = rng.choice(train_pool)
        seq = load_seq(path)
        b = batch_for_k(seq, a.anchors, rng)
        if b is None:
            continue
        loss, grads = vg(model, seq, *b, short, cycle_weights(path, seq, b[0]))
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        run.append(loss.item())
        pk = mx.get_peak_memory() / 2**30
        if pk > peak[0]:
            peak = (pk, seq["T"])
        mx.reset_peak_memory()
        del loss, grads, seq
        if pk > 40:     # E111: a long sequence's step peaks at 130-160 GB; left in MLX's pool until the next settle,
            gpuguard.settle()   # that put 55 GB into the compressor within 750 steps (memguard stopped the run)
        if step % 10 == 0:
            gpuguard.settle()
            gpuguard.check(f"step {step}")
        if step % 50 == 0:
            msg = (f"step {step}: train_loss={np.mean(run[-50:]):.4f} lr={sched(step).item():.2e} {(time.time()-t0)/step:.2f}s/step"
                   f" mlx active {mx.get_active_memory() / 2**30:.1f} GB, peak {peak[0]:.1f} GB (a step of {peak[1]} tokens)")
            peak = (0.0, 0)
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            msg = f"step {step}: {fmt(evaluate(), base)}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            save_bf16(model, os.path.join(a.out, f"step-{step}", "mtp.safetensors"))

    del target, model, trainer
    gpuguard.settle()
    print(f"TRAIN COMPLETE in {time.time()-t0:.1f}s; AGX={gpuguard.check('end')}", flush=True)


if __name__ == "__main__":
    main()
