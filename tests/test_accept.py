#!/usr/bin/env python3
"""accept.py must give oMLX's stochastic verify, exactly.

1. Cutoff and kept mass: on rows shaped like the model's (softcapped bf16 logits, padded vocab,
   flat and peaked, many ties), the kernel's top-p cutoff equals a float64 reference of
   oMLX's rule (drop a token once the mass of strictly likelier tokens reaches top_p * total;
   ties kept), and its kept mass sum exp(lp/T) matches.
2. End to end: drafts from draftfuse's sparse sampler, verified by the kernels through oMLX's
   _verify_stochastic/_settled_verify (dense redraw on exact=0): emitted tokens follow the
   target's filtered distribution as closely as direct draws (test_draftfuse.acceptance).

  $OMLX_PY -I tests/test_accept.py
"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import accept  # noqa: E402

V = 201024


def model_like_rows(rng):
    def softcap(x):
        x = mx.array(x.astype(np.float32)).astype(mx.bfloat16).astype(mx.float32)
        y = mx.tanh(x / 30.0) * 30.0
        y = mx.where(mx.arange(V) < 200058, y, -mx.inf)
        return y - mx.logsumexp(y, axis=-1, keepdims=True)

    peaked = rng.normal(0, 2.5, V); peaked[rng.integers(0, 200000, 8)] += 14
    wide = rng.normal(0, 2.0, V); wide[rng.integers(0, 200000, 600)] += 7
    one = rng.normal(0, 1.0, V); one[77] += 45
    flat = rng.normal(0, 0.3, V)
    yield "peaked", softcap(peaked)
    yield "wide nucleus", softcap(wide)
    yield "one token", softcap(one)
    yield "flat (overflow)", softcap(flat)
    yield "normal*3", softcap(rng.normal(0, 3.0, V))


def reference(row, top_p, temp):
    v = row.astype(np.float64)
    fin = np.isfinite(v)
    vals = np.unique(v[fin])[::-1]                      # distinct, descending
    mass = np.array([np.exp(x) * np.sum(v == x) for x in vals])
    total = np.exp(v[fin]).sum()
    above = np.concatenate([[0.0], np.cumsum(mass)[:-1]])
    kept = above < top_p * total
    cut = vals[kept].min()
    z = np.exp(v[fin & (v >= cut)] / temp).sum()
    return cut, z, int((v == cut).sum())


def real_rows(n_per_text=40):
    """Teacher-forced target log-probs of the real model on this repo's texts."""
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,overlap")
    here = Path(__file__).resolve().parents[1]
    out = []
    for f in ("draftfuse.py", "NOTES.md", "accept.py"):
        ids = tok.encode((here / f).read_text()[:5000])[:800]
        lg = model(mx.array([ids]), cache=make_prompt_cache(model))[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        step = max(1, len(ids) // n_per_text)
        out += [(f"{f}@{i}", lp[i]) for i in range(0, len(ids), step)][:n_per_text]
    return out


def cutoffs(rows, verbose=False):
    ok, n_ok, n_over = True, 0, 0
    for temp in (1.0, 0.7):
        for start in range(0, len(rows) - 2, 3):
            group = rows[start:start + 3]
            lp = mx.stack([r for _, r in group])
            drafts = mx.array([0, 1], dtype=mx.int32)
            qids = mx.array(np.arange(64).reshape(2, 32), dtype=mx.int32)
            qlogq = mx.full((2, 32), -np.log(32.0), dtype=mx.float32)
            packet, cuts, oks, zs, cnt = accept.verify_packet(lp, drafts, qids, qlogq, 0.95, temp, debug=True)
            mx.eval(packet, cuts, oks, zs, cnt)
            for r, (name, row) in enumerate(group):
                if not int(oks[r].item()):
                    n_over += 1
                    continue
                rc, rz, ties = reference(np.array(row), 0.95, temp)
                kc, kz = float(cuts[r].item()), float(zs[r].item())
                zerr = abs(kz - rz) / rz
                good = kc == np.float32(rc) and zerr < 1e-4
                n_ok += good
                ok &= good
                if verbose or not good:
                    print(f"temp={temp} {name:18s} cutoff {kc:+.5f} (ref {rc:+.5f}, {ties} tied) "
                          f"kept mass rel err {zerr:.1e} {'ok' if good else 'FAIL'}")
    print(f"cutoffs: {n_ok} rows match the float64 reference, {n_over} overflowed to the dense redraw "
          f"({'ok' if ok else 'FAIL'})")
    return ok


def main():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    import test_draftfuse as T

    rng = np.random.default_rng(5)
    print("synthetic rows:")
    ok = cutoffs(list(model_like_rows(rng)), verbose=True)
    print("real model rows:")
    ok &= cutoffs(real_rows())
    accept.activate()                                   # route _verify_stochastic through the kernels
    ok &= T.acceptance(nucleus=True)
    ok &= T.acceptance(nucleus=True, flat=True)
    # negative control: a wrong cutoff (top_p 0.8 instead of the sampler's 0.95) must fail
    orig = accept.verify_packet
    accept.verify_packet = lambda lp, d, i, q, top_p, temp, debug=False: orig(lp, d, i, q, 0.8, temp)
    bad = T.acceptance(nucleus=True, trials=8000)
    accept.verify_packet = orig
    print("negative control (wrong top_p) detected:", not bad)
    ok &= not bad
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
