#!/usr/bin/env python3
"""What a two-stage verify LM head would do to the sampled distribution (measurement only).

  source ~/src/inkling-kernels/tools/live_env.sh
  ~/.local/share/uv/tools/omlx/bin/python -I tests/head_twostage.py [blocks] [rows]
  env: SCREEN_BITS=4      bits of the screening copy
       STEP=1|rows        1: blocks advance one token, so each position is seen ROWS times (the
                          first run); rows: blocks advance ROWS tokens, every row a new position
       TEXT=path          the teacher-forced text (default: the repo's NOTES.md)

The verify LM head reads all 463 MB of 8-bit weights for every block and is bandwidth-bound (464 us
at 3 rows, 489 at 4). A two-stage head would screen with a 4-bit copy (half the bytes; draftq.py
already builds one for the drafter) and recompute the exact 8-bit logits only for the top M tokens
of the screen; the rest keep their 4-bit logits. That is NOT exact: the tail's mass, and so the
normalizer and the top-p cutoff, come from approximate logits. This script measures how far off it
is on real verify rows (teacher-forced NOTES.md text, final-norm hidden states of the live stack).

The cutoff rule matters. oMLX drops a token once the mass of STRICTLY likelier tokens reaches
top_p x total, so tokens with equal logits share one fate (omlx/utils/sampling.py apply_top_p;
accept.py states the same rule). The head's output is bfloat16, so equal logits are common. The
first version of this script cut by position in a sort instead, which splits a group of equal
logits at the cutoff by sort order, and the order of equal entries depends on unrelated entries of
the row. Both rules are printed: "ties" is the server's, "order" is the first version's.

  miss        rows whose exact nucleus is not contained in the top-M screen (a nucleus token
              would keep an approximate logit)
  cutoff      rows whose nucleus (the set after top-p 0.95) differs at all
  moved mass  probability of the tokens whose membership changed: how often a draw with the same
              random numbers would land on a different token
  TV          between the exact filtered distribution and the two-stage one
  full KL/TV  of the unfiltered distributions (top-p off), and the log normalizer's error
"""
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(os.environ.get("FABLE_REPO") or Path.home() / "src/inkling-kernels")
sys.path.insert(0, str(REPO))
import decode_bench as db  # noqa: E402

BLOCKS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
STEP = ROWS if os.environ.get("STEP", "1") == "rows" else 1
KERNELS = os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
TOP_P = 0.95
MS = (256, 1024, 4096, 16384)

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402
from omlx.utils.sampling import apply_top_p  # noqa: E402

model, tok = db.load()
db.install_kernels(model, KERNELS)
owner = model
head = owner.lm_head
w = mx.dequantize(head.weight, head.scales, head.get("biases"), head.group_size, head.bits)
BITS = int(os.environ.get("SCREEN_BITS", "4"))
w4, s4, b4 = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=BITS)
mx.eval(w4, s4, b4)
del w
tail = M._logit_tail
hs = []
orig = M.Model.logits_from_hidden


def capture(self, h):
    hs.append(h)
    return orig(self, h)


M.Model.logits_from_hidden = capture
TEXT = Path(os.environ.get("TEXT") or REPO / "NOTES.md")
text = TEXT.read_text()
toks = tok.encode(text)
cache = make_prompt_cache(model)
mx.eval(model(mx.array([toks[:1024]]), cache=cache))
hs.clear()
pos = 1024
assert pos + BLOCKS * STEP + ROWS < len(toks), f"{TEXT.name} is too short for that many blocks ({len(toks)} tokens)"
for _ in range(BLOCKS):
    out = bg._call_backbone_captured(model, mx.array([toks[pos:pos + ROWS]]), cache, n_confirmed=1,
                                     capture_layer_ids=None)[0]
    mx.eval(out)
    if STEP == 1:
        model.mtp_partial_rollback(cache, 0, ROWS - 1)       # keep the confirmed token only
    else:
        bg._clear_rollback(cache)                            # every row accepted: nothing to cut
    pos += STEP
M.Model.logits_from_hidden = orig
H = mx.concatenate([h.reshape(-1, h.shape[-1]) for h in hs], axis=0)
mx.eval(H)
n = H.shape[0]
print(f"{n} verify rows of {TEXT.name} ({BLOCKS} blocks x {ROWS} rows at 1024+ context, {BLOCKS * STEP + ROWS - STEP} distinct positions), "
      f"vocabulary {head.weight.shape[0]}")


def logits(fn):
    out = []
    for i in range(0, n, 16):
        z = tail(fn(H[i:i + 16][None]), owner._softcap, owner._vocab_bias)[0].astype(mx.float32)
        out.append(np.array(z))
    return np.concatenate(out, axis=0).astype(np.float64)


Z = logits(lambda h: head(h))
Z4 = logits(lambda h: mx.quantized_matmul(h, w4, s4, b4, transpose=True, group_size=64, bits=BITS))
raw = head(H[:1][None])
print(f"screen: {BITS}-bit copy of the head; the head's output is {raw.dtype}, the logits after the tail {tail(raw, owner._softcap, owner._vocab_bias).dtype}")
fin = np.isfinite(Z) & np.isfinite(Z4)                  # the vocabulary bias bans some tokens (-inf)
err = np.where(fin, Z4 - np.where(fin, Z, 0.0), 0.0)
sd = np.array([Z[i][fin[i]].std() for i in range(n)])
print(f"{BITS}-bit screen vs exact logits: rms error {np.sqrt((err[fin] ** 2).mean()):.3f} nats, "
      f"p99 |error| {np.quantile(np.abs(err[fin]), 0.99):.3f}, max {np.abs(err[fin]).max():.3f}; "
      f"exact logit sd per row {sd.mean():.2f}; banned tokens {int((~fin).sum(axis=1).max())}")
del err


def nucleus(z):
    """Top-p at temperature 1 under both cutoff rules.

    Returns {rule: (filtered probabilities, kept mask)}, the log normalizer, the unfiltered
    probabilities, and the rows where the cut by position falls inside a group of equal logits.
    """
    lse = np.logaddexp.reduce(z, axis=1, keepdims=True)
    p = np.exp(z - lse)
    order = np.argsort(-p, axis=1)
    ps = np.take_along_axis(p, order, axis=1)
    before = np.cumsum(ps, axis=1) - ps                      # mass ahead of each token in the sort
    first = np.ones(ps.shape, dtype=bool)
    first[:, 1:] = ps[:, 1:] != ps[:, :-1]                   # first token of each group of equal logits
    strict = np.maximum.accumulate(np.where(first, before, -1.0), axis=1)   # mass of strictly likelier tokens
    k = np.minimum((before < TOP_P).sum(axis=1), ps.shape[1] - 1)           # tokens kept by position
    split = np.take_along_axis(ps, k[:, None], axis=1)[:, 0] == np.take_along_axis(ps, (k - 1)[:, None], axis=1)[:, 0]
    out = {}
    for rule, ahead in (("ties", strict), ("order", before)):
        keep = np.zeros(ps.shape, dtype=bool)
        np.put_along_axis(keep, order, ahead < TOP_P, axis=1)
        q = np.where(keep, p, 0.0)
        out[rule] = (q / q.sum(axis=1, keepdims=True), keep)
    return out, lse[:, 0], p, split


def full_kl(pa, za, la, zb, lb):
    """KL of the unfiltered softmax distributions (what check_logits.py reports against stock)."""
    with np.errstate(invalid="ignore"):
        return np.where(pa > 0, pa * ((za - la[:, None]) - (zb - lb[:, None])), 0.0).sum(axis=1)


EX, LSE, PF, SPLIT = nucleus(Z)
top64 = np.sort(Z, axis=1)[:, -64:]
distinct = np.array([np.unique(r).size for r in top64])
print(f"equal logits: the 64 likeliest tokens of a row hold a median of {int(np.median(distinct))} distinct values; "
      f"in {100 * SPLIT.mean():.1f}% of rows a cut by position falls inside a group of equal logits")
for rule in ("ties", "order"):
    size = EX[rule][1].sum(axis=1)
    print(f"exact nucleus size ({rule} rule): median {int(np.median(size))}, p90 {int(np.quantile(size, 0.9))}, max {int(size.max())}")
rank4 = np.argsort(np.argsort(-Z4, axis=1), axis=1)          # rank of every token in the screen
worst = np.where(EX["ties"][1], rank4, -1).max(axis=1)       # deepest screen rank of a nucleus token
print(f"deepest screen rank of an exact-nucleus token: median {int(np.median(worst))}, "
      f"p99 {int(np.quantile(worst, 0.99))}, max {int(worst.max())}")

rows = {"ties": [], "order": []}
common = []
for Mtop in MS:
    top = rank4 < Mtop
    Zh = np.where(top, Z, Z4)
    RES, LSEh, PFh, _ = nucleus(Zh)
    kl = full_kl(PF, Z, LSE, Zh, LSEh)
    ftv = 0.5 * np.abs(PF - PFh).sum(axis=1)
    common.append((Mtop, kl.mean(), kl.max(), ftv.mean(), ftv.max(), np.abs(LSEh - LSE).max()))
    for rule in rows:
        P, KEEP = EX[rule]
        Ph, KEEPh = RES[rule]
        diff = KEEP != KEEPh
        moved = np.where(diff, np.maximum(P, Ph), 0.0).sum(axis=1)   # probability of tokens whose membership changed
        tv = 0.5 * np.abs(P - Ph).sum(axis=1)
        rows[rule].append((Mtop, float((KEEP & ~top).any(axis=1).mean()), float(diff.any(axis=1).mean()),
                           moved.mean(), moved.max(), tv.mean(), tv.max()))
    del RES, PFh, Zh
print("two-stage head: exact logits for the top M of the screen, screen logits for the rest")
for rule, label in (("ties", "top-p as oMLX applies it (equal logits share one fate)"),
                    ("order", "top-p cut by position in a sort (this script's first version; not the server's rule)")):
    print(f"-- {label}")
    print(f"{'M':>6} {'miss':>7} {'cutoff':>7} {'moved mass':>11} {'max':>9} {'TV mean':>9} {'TV max':>9}")
    for Mtop, miss, cut, mv, mvx, tv, tvx in rows[rule]:
        print(f"{Mtop:>6} {100 * miss:6.2f}% {100 * cut:6.2f}% {mv:11.2e} {mvx:9.2e} {tv:9.2e} {tvx:9.2e}")
print("-- unfiltered distributions (top-p off)")
print(f"{'M':>6} {'full KL mean':>13} {'max':>9} {'full TV mean':>13} {'max':>9} {'|dlogZ| max':>12}")
for Mtop, klm, klx, tvm, tvx, dz in common:
    print(f"{Mtop:>6} {klm:13.2e} {klx:9.2e} {tvm:13.2e} {tvx:9.2e} {dz:12.2e}")


def kept_omlx(z):
    """The kept set as oMLX's own code computes it: batch_generator._logprobs, then apply_top_p (float32)."""
    out = []
    for i in range(0, n, 32):
        zz = mx.array(z[i:i + 32].astype(np.float32))
        lp = zz - mx.logsumexp(zz, axis=-1, keepdims=True)
        out.append(np.array(apply_top_p(lp, TOP_P) > -float("inf")))
    return np.concatenate(out, axis=0)


a = kept_omlx(Z)
print(f"check against oMLX's apply_top_p on the exact logits: the ties rule gives the same nucleus in "
      f"{100 * (a == EX['ties'][1]).all(axis=1).mean():.1f}% of rows, the order rule in {100 * (a == EX['order'][1]).all(axis=1).mean():.1f}%")
for Mtop in (4096, 16384):
    b = kept_omlx(np.where(rank4 < Mtop, Z, Z4))
    d = (a != b).any(axis=1)
    print(f"oMLX's apply_top_p, exact head vs two-stage at M = {Mtop}: the nucleus differs in {int(d.sum())} of {n} rows ({100 * d.mean():.2f}%)")
P4full = np.where(fin, Z4, Z)
RES4, LSE4, PF4, _ = nucleus(P4full)
kl4 = full_kl(PF, Z, LSE, P4full, LSE4)
print(f"for scale, the screen alone as the head: full KL mean {kl4.mean():.2e}, filtered TV mean (ties rule) "
      f"{(0.5 * np.abs(EX['ties'][0] - RES4['ties'][0]).sum(axis=1)).mean():.2e}; "
      f"the live kernel stack against stock is KL 1.4e-3 (check_logits.py)")
