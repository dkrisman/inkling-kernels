#!/usr/bin/env python3
"""D2: offline acceptance of a DSpark drafter checkpoint as production runs it.

usage: eval_accept.py DATADIR [--ckpt mtp.safetensors ...] [--split heldout] [--anchors 64] [--max-seqs N]

For each checkpoint (default: the Intuit drafter production uses), the drafter is evaluated the way
production runs it:
  - draft layers fake-quantized to 4-bit affine, group 64 (draftq layers4);
  - base logits through a 4-bit copy of the target's LM head (draftq head4);
  - the Markov bias through the folded matrix lm_head @ hidden_out at 8-bit (draftq fold8);
  - logits restricted to the drafter shortlist (data/draft-shortlist-32768.npy) united with the
    sequence's own tokens so far (draftshort history);
  - the draft distribution q: draftfuse's candidate rule, the 32 likeliest then top-p 0.95 at
    temperature 1, renormalized.
Against the teacher p (the target's top-64 at that position, top-p 0.95 as oMLX applies it), per draft
position j: expected acceptance a_j = sum_v min(p_j, q_j), teacher-forced (both on the true prefix),
and tokens per cycle at fixed depth 3, 1 + a1 + a1 a2 + a1 a2 a3 per anchor. Reported per category.
"""
import argparse
import collections
import glob
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

import decode_bench as db  # noqa: E402
import gpuguard  # noqa: E402
from dspark_train import DraftTrainer, mix_rmsnorm  # noqa: E402
from train import K, SHORTLIST, W_INTUIT, batch_for, load_seq  # noqa: E402


def fq(w, bits):
    q = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=bits)
    return mx.dequantize(*q, group_size=64, bits=bits).astype(mx.bfloat16)


class ProdDrafter:
    """A checkpoint as production runs it (see the module docstring)."""

    def __init__(self, ckpt, target):
        from omlx.patches.inkling2 import dspark as DS
        cfg = DS.Inkling2DSparkConfig.from_target_config(json.loads((Path(db.MODEL) / "config.json").read_text()))
        m = DS.Inkling2DSparkModel(cfg)
        m.load_weights(list(mx.load(ckpt).items()), strict=True)
        m.bind(target)
        for name, mod in m.named_modules():
            if name.startswith("layers.") and isinstance(mod, nn.Linear):
                mod.weight = fq(mod.weight, 4)
        self.tr = DraftTrainer(m, target)
        W8 = self.tr.W                                                   # the target head (8-bit, dequantized)
        self.W4 = fq(W8, 4)
        ho = m.markov_head.hidden_out
        fold = (W8.astype(mx.float32) @ ho.weight.astype(mx.float32)).astype(mx.bfloat16)
        self.fold = fq(fold, 8)
        self.fold_bias = (W8.astype(mx.float32) @ ho.bias.astype(mx.float32)).astype(mx.bfloat16)
        mx.eval(m.parameters(), self.W4, self.fold, self.fold_bias)
        self.m = m

    def q(self, seq, anchors, short):
        tr, m = self.tr, self.m
        taps, tokens, T = seq["taps"], seq["tokens"], seq["T"]
        Tc = min(T, max(anchors) + 1)                                       # context rows any anchor can attend
        ctx = tr.context_kv(taps[:Tc])
        dh = tr.block_hidden(ctx, tokens, anchors, Tc)                      # [nA, 7, H]
        anc = mx.array(anchors, dtype=mx.int32)
        prev = mx.take(tokens, anc[:, None] + mx.arange(K, dtype=mx.int32)[None, :])
        mh = m.markov_head
        newest = mx.take(taps, anc - 1, axis=0)
        rows_f = mix_rmsnorm(newest, m.fuse_weight[-1], mh.dflare_norm.weight, mh._eps)
        state = mx.zeros((len(anchors), mh.rank), dtype=mx.bfloat16)
        r = mh.rank
        qs = []
        hist = np.asarray(tokens)
        for j in range(K):
            inp = mx.concatenate([state, mh.markov_w1(prev[:, j]).astype(mx.bfloat16),
                                  dh[:, j].astype(mx.bfloat16), rows_f.astype(mx.bfloat16)], axis=-1)
            proj = mh.rnn_proj(inp).astype(mx.float32)
            gate = mx.sigmoid(proj[:, :r]).astype(mx.bfloat16)
            state = (gate * state).astype(mx.bfloat16) + ((1.0 - gate) * mx.tanh(proj[:, r:2 * r]).astype(mx.bfloat16)).astype(mx.bfloat16)
            latent = mx.tanh(proj[:, 2 * r:]).astype(mx.bfloat16)
            base = (dh[:, j].astype(mx.bfloat16) @ self.W4.T).astype(mx.float32)
            bias = (latent @ self.fold.T + self.fold_bias).astype(mx.float32)
            logits = base + bias
            if tr.softcap:
                logits = mx.tanh(logits / tr.softcap) * tr.softcap
            # shortlist + this anchor's history (tokens up to and including the anchor)
            allowed = np.zeros(tr.V, dtype=bool)
            allowed[short] = True
            allowed[tr.unpadded:] = False
            masks = []
            for p in anchors:
                a_ = allowed.copy()
                a_[np.unique(hist[:p + 1])] = True
                a_[tr.unpadded:] = False
                masks.append(a_)
            logits = mx.where(mx.array(np.stack(masks)), logits, -mx.inf)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            # candidate rule: top-32, then top-p 0.95 (keep while preceding mass < 0.95), renormalize
            top = mx.argpartition(-lp, 31, axis=-1)[:, :32]
            tl = mx.take_along_axis(lp, top, axis=-1)
            order = mx.argsort(-tl, axis=-1)
            tl, top = mx.take_along_axis(tl, order, axis=-1), mx.take_along_axis(top, order, axis=-1)
            pr = mx.exp(tl - mx.logsumexp(tl, axis=-1, keepdims=True))
            keep = (mx.cumsum(pr, axis=-1) - pr) < 0.95
            pr = mx.where(keep, pr, 0.0)
            pr = pr / pr.sum(axis=-1, keepdims=True)
            qs.append((np.array(top), np.array(pr)))
        return qs


def evaluate(drafter, files, short, anchors_n, seed=0):
    from train import teacher
    rng = random.Random(seed)
    per_cat = collections.defaultdict(list)
    for f in files:
        seq = load_seq(f)
        b = batch_for(seq, anchors_n, rng)
        if b is None:
            continue
        anchors, t_ids, t_p = b
        qs = drafter.q(seq, anchors, short)
        acc = np.zeros((len(anchors), K))
        for j in range(K):
            q_ids, q_p = qs[j]
            for i in range(len(anchors)):
                qd = dict(zip(q_ids[i].tolist(), q_p[i].tolist()))
                acc[i, j] = sum(min(pp, qd.get(int(t), 0.0)) for t, pp in zip(t_ids[i, j], t_p[i, j]) if pp > 0)
        tpc = 1 + acc[:, 0] + acc[:, 0] * acc[:, 1] + acc[:, 0] * acc[:, 1] * acc[:, 2]
        per_cat[seq["meta"].get("category", "?")].append(np.concatenate([acc, tpc[:, None]], 1))
        per_cat["all"].append(np.concatenate([acc, tpc[:, None]], 1))
        del qs, seq
        gpuguard.settle()                                         # E31
        gpuguard.check(f)
    return {c: np.concatenate(v, 0).mean(0) for c, v in per_cat.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--ckpt", nargs="*", default=[W_INTUIT])
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--anchors", type=int, default=64)
    ap.add_argument("--max-seqs", type=int, default=0)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.data, "*.npz")))
    files = [f for f in files if json.loads(str(np.load(f)["meta"])).get("split", "train") == a.split]
    if a.max_seqs:
        files = files[:a.max_seqs]
    target, _ = db.load()
    short = np.unique(np.load(SHORTLIST).astype(np.int64))
    print(f"{len(files)} {a.split} sequences, {a.anchors} anchors each")
    for ck in a.ckpt:
        res = evaluate(ProdDrafter(ck, target), files, short, a.anchors)
        print(f"== {ck}")
        for c in sorted(res, key=lambda c: (c != "all", c)):
            v = res[c]
            print(f"   {c:<11} a1 {v[0]:.4f}  a2 {v[1]:.4f}  a3 {v[2]:.4f}  tokens/cycle (depth 3) {v[3]:.4f}")


if __name__ == "__main__":
    main()
