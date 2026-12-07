#!/usr/bin/env python3
"""The two-stage head's kernels (kernels/head2.py) against the live head, on real verify rows.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_head2.py [blocks]
  env: TEST_TARGET=4096 (tokens rescored per row), TEXT=file

Verify blocks of 3, 4 and 2 rows of teacher-forced text (every row a new position) run through
oMLX's verify wrapper with the live kernels; each block's final hidden rows and the live head's
output for them (the row-exact tile, taken inside the armed call) are kept. The two-stage head
then runs on the same hidden rows, and per block:

  bits      a token whose screen logit reaches its row's threshold in any row must carry the
            live head's bits in every row; every other token must carry the screen's bits
  count     tokens at or above the threshold per row, and the union over the block's rows
  fidelity  oMLX's top-p rule (ties kept) on the softcapped logits of both heads: rows with a
            nucleus token left on a screen logit, rows whose nucleus changes, the mass that
            moved, and the KL of the unfiltered distributions
  K-cert    the acceptance kernels draw from the two-stage rows at 256, 1,024 and 4,096 exact
            tokens (TEST_CERT_TARGETS); every row in which top-p keeps a token that is not the
            exact head's must fail the certificate, and the kernel's verdict must match the host's
"""
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [(_root := str(REPO)), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import head2 as H2  # noqa: E402

BLOCKS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
TARGET = int(os.environ.get("TEST_TARGET", "4096"))
KERNELS = os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
TEXT = Path(os.environ.get("TEXT") or REPO / "NOTES.md")
TOP_P = 0.95
ROWS_LIST = [int(r) for r in os.environ.get("TEST_ROWS", "3,4,2").split(",") if r]   # wide blocks: e.g. 3,4,2,6,8,12,16

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, KERNELS)
assert H2.supported(model.lm_head, mx.zeros((1, 3, model.lm_head.scales.shape[-1] * model.lm_head.group_size), dtype=mx.bfloat16))
caps = []
orig = M.Model.logits_from_hidden


def capture(self, h):
    ex = self.lm_head(h)                                 # inside the armed verify call: the row-exact tile
    caps.append((h, ex))
    tail = M._logit_tail_compiled if h.shape[-2] <= M._COMPILED_MAX_TOKENS else M._logit_tail
    return tail(ex, self._softcap, self._vocab_bias)


toks = tok.encode(TEXT.read_text())
cache = make_prompt_cache(model)
mx.eval(model(mx.array([toks[:1024]]), cache=cache))
M.Model.logits_from_hidden = capture
pos, sets = 1024, {}
for rows in ROWS_LIST:
    caps.clear()
    for _ in range(BLOCKS):
        out = bg._call_backbone_captured(model, mx.array([toks[pos:pos + rows]]), cache, n_confirmed=1,
                                         capture_layer_ids=None)[0]
        mx.eval(out, caps[-1][0], caps[-1][1])
        bg._clear_rollback(cache)                        # every row accepted: nothing to cut
        pos += rows
    sets[rows] = list(caps)
M.Model.logits_from_hidden = orig
print(f"{TEXT.name}: {BLOCKS} blocks each of {', '.join(map(str, ROWS_LIST))} rows at 1024+ context; target {TARGET} exact tokens per row, "
      f"K-thr samples every {H2.STRIDE}th token")


def nucleus(z):
    """oMLX's top-p at temperature 1 (ties kept) -> filtered probabilities, kept mask, log normalizer, probabilities."""
    lse = np.logaddexp.reduce(z, axis=1, keepdims=True)
    p = np.exp(z - lse)
    order = np.argsort(-p, axis=1)
    ps = np.take_along_axis(p, order, axis=1)
    before = np.cumsum(ps, axis=1) - ps
    first = np.ones(ps.shape, dtype=bool)
    first[:, 1:] = ps[:, 1:] != ps[:, :-1]
    strict = np.maximum.accumulate(np.where(first, before, -1.0), axis=1)
    keep = np.zeros(ps.shape, dtype=bool)
    np.put_along_axis(keep, order, strict < TOP_P, axis=1)
    q = np.where(keep, p, 0.0)
    return q / q.sum(axis=1, keepdims=True), keep, lse[:, 0], p


def chunk_hits(hit_rows):
    """[rows, V]: the tokens K-res rescores in each row (hit in any row of that row's chunk)."""
    out = np.zeros_like(hit_rows)
    for a, c in H2.chunks(hit_rows.shape[0]):
        out[a:a + c] = hit_rows[a:a + c].any(axis=0)[None, :]
    return out


def bits(a, rows):
    return np.array(a.reshape(rows, -1).view(mx.uint16))


failed = False
tail = M._logit_tail
GEOMS = [int(g) for g in os.environ.get("TEST_GEOMS", "8,16,32").split(",") if g]
for rows, items in sets.items():
    bad_hit = bad_rest = n_hit = 0
    bad_geom = {g: 0 for g in GEOMS}
    ks, unions, thrs, lo, hi = [], [], [], [], []
    miss = cut = nrow = 0
    moved, kl = [], []
    for h, ex in items:
        y, scr, thr = H2.two_stage(model, h, TARGET, parts=True)
        z = tail(ex, model._softcap, model._vocab_bias)[0].astype(mx.float32)
        zh = tail(y, model._softcap, model._vocab_bias)[0].astype(mx.float32)
        mx.eval(y, scr, thr, z, zh)
        yb, eb, sb = bits(y, rows), bits(ex, rows), bits(scr, rows)
        for g in GEOMS:                                  # the other K-res geometries: the same output, bit for bit
            fl = h.reshape(rows, -1)
            yg = mx.concatenate([H2.rescore(model.lm_head, fl[a:a + c], scr[a:a + c], thr[a:a + c], geom=g)
                                 for a, c in H2.chunks(rows)], axis=0)
            bad_geom[g] += int((bits(yg, rows) != yb).sum())
        sf, t = np.array(scr.astype(mx.float32)), np.array(thr)
        hit_rows = sf >= t[:, None]
        hit = hit_rows.any(axis=0)
        rh = chunk_hits(hit_rows)
        bad_hit += int((yb[rh] != eb[rh]).sum())
        bad_rest += int((yb[~rh] != sb[~rh]).sum())
        n_hit += int(rh.sum())
        ks += [int(k) for k in hit_rows.sum(axis=1)]
        unions.append(int(hit.sum()))
        thrs += [float(v) for v in t]
        lo.append(float(sf.min())); hi.append(float(sf.max()))
        Z, Zh = np.array(z).astype(np.float64), np.array(zh).astype(np.float64)
        P, KEEP, LSE, PF = nucleus(Z)
        Ph, KEEPh, LSEh, _ = nucleus(Zh)
        diff = KEEP != KEEPh
        miss += int((KEEP & ~rh).any(axis=1).sum())
        cut += int(diff.any(axis=1).sum())
        nrow += rows
        moved += list(np.where(diff, np.maximum(P, Ph), 0.0).sum(axis=1))
        with np.errstate(invalid="ignore"):
            kl += list(np.where(PF > 0, PF * ((Z - LSE[:, None]) - (Zh - LSEh[:, None])), 0.0).sum(axis=1))
    ok = bad_hit == 0 and bad_rest == 0 and not any(bad_geom.values())
    failed |= not ok
    print(f"{rows} rows: {'PASS' if ok else 'FAIL'}  rescored values differing from the live head {bad_hit} of {n_hit}, "
          f"other values differing from the screen {bad_rest}; values differing with {'/'.join(map(str, GEOMS))} tokens "
          f"per simdgroup {'/'.join(str(bad_geom[g]) for g in GEOMS)}")
    print(f"   tokens at or above the threshold per row: median {int(np.median(ks))}, min {min(ks)}, max {max(ks)}; "
          f"union over the block's rows: median {int(np.median(unions))}, max {max(unions)}")
    print(f"   thresholds {min(thrs):.2f} to {max(thrs):.2f}; screen logits {min(lo):.1f} to {max(hi):.1f}")
    print(f"   fidelity over {nrow} rows: nucleus token left on a screen logit {miss}, nucleus changed {cut} "
          f"({100 * cut / nrow:.2f}%), moved mass mean {np.mean(moved):.2e} (max {np.max(moved):.2e}), "
          f"KL top-p off mean {np.mean(kl):.2e} (max {np.max(kl):.2e})")

# K-cert, with the real acceptance kernels drawing from the two-stage rows: a row in which top-p
# keeps a token that does not carry the exact head's logit must fail the certificate. Small
# targets make such rows common; the certificate may also fail rows that are fine (it is a
# sufficient condition), which only costs a redraw.
import accept as A  # noqa: E402

cap = float(model._softcap)
for target in [int(t) for t in os.environ.get("TEST_CERT_TARGETS", "256,1024,4096").split(",") if t]:
    c = dict(rows=0, inexact=0, flagged=0, missed=0, blocks=0, block_flag=0, disagree=0, kept_diff=0, overflow=0)
    for rows, items in sets.items():
        for h, ex in items:
            y, scr, thr = H2.two_stage(model, h, target, parts=True)
            zh = tail(y, model._softcap, model._vocab_bias)                  # [1, rows, V], as the cycle sees it
            flat = zh[0]
            lp = flat - mx.logsumexp(flat, axis=-1, keepdims=True)
            k = rows - 1
            drafts = mx.arange(1, k + 1).astype(mx.uint32)                   # the cutoffs do not depend on the drafts
            packet, cuts, oks, _, _ = A.verify_packet(lp, drafts, drafts[:, None].astype(mx.int32),
                                                      mx.zeros((k, 1), dtype=mx.float32), TOP_P, 1.0, debug=True)
            out, why = H2.certify(packet, cuts, thr, zh, lp, cap)
            mx.eval(out, why, cuts, oks, lp, y, thr, flat)
            w = int(why.item())
            yb, eb = bits(y, rows), bits(ex, rows)
            LP, C, T = np.array(lp).astype(np.float64), np.array(cuts).astype(np.float64), np.array(thr).astype(np.float64)
            F = np.array(flat).astype(np.float64)
            kept = LP >= C[:, None]                                          # what the acceptance kernel keeps
            inexact = (kept & (yb != eb)).any(axis=1)                        # a kept token that is not the exact head's
            edge = np.tanh(T / cap) * cap - (F[:, 0] - LP[:, 0])
            cert = edge + H2.MARGIN < C
            c["rows"] += rows
            c["inexact"] += int(inexact.sum())
            c["flagged"] += int((~cert).sum())
            c["missed"] += int((inexact & cert).sum())
            c["blocks"] += 1
            c["block_flag"] += int(not w & 2)
            c["disagree"] += int(bool(w & 2) != bool(cert.all())) + int(int(out[-1].item()) != int(bool(w & 1) and bool(w & 2)))
            c["overflow"] += int(not w & 1)
            c["kept_diff"] += int((nucleus(F)[1] != kept).any(axis=1).sum())
    ok = c["missed"] == 0 and c["disagree"] == 0
    failed |= not ok
    print(f"certificate at {target} exact tokens: {'PASS' if ok else 'FAIL'}  {c['rows']} rows in {c['blocks']} blocks; "
          f"rows where top-p keeps a token off the exact logit {c['inexact']}, of them not flagged {c['missed']}; "
          f"rows flagged {c['flagged']} ({100 * c['flagged'] / c['rows']:.2f}%), blocks flagged {c['block_flag']}; "
          f"kernel and host verdicts disagree {c['disagree']}; acceptance overflows {c['overflow']}; "
          f"rows where the kernel's kept set differs from the ties rule {c['kept_diff']}")
print("FAIL" if failed else "PASS")
sys.exit(1 if failed else 0)
