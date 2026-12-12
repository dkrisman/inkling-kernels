#!/usr/bin/env python3
"""Re-capture existing distillation sequences on the current oMLX + kernel stack (NOTES E51).

The drafter learns from the target's hidden-state taps, so a drafter trained on one stack's taps can
draft worse on another's (E50: the routed long trunk, trained on 0.8.3 taps, gains nothing on 0.8.4).
This replays each sequence's tokens exactly as gen_capture.py produced them: the prompt is prefilled
in 2,048-token chunks, then the completion is fed one token at a time through the verify entry point.
It records new taps and the target's top-64 next-token log-probabilities in the same .npz layout.
Nothing is sampled: the tokens are the stored ones.

  python3 recapture.py OUTDIR SRC_DIR[,SRC_DIR...] [--prefix long] [--split heldout] [--max-seqs N] [--tags a,b] [--worker i --workers n]

Output ids are <tag>-<id> when several source directories hold the same ids (gen and gen-b do).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx.core as mx  # noqa: E402

import gpuguard  # noqa: E402
from gen_capture import TAP_IDS, TOPK, prefill_captured  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("src", help="comma list of source directories")
    ap.add_argument("--prefix", default="", help="only ids starting with this (e.g. long)")
    ap.add_argument("--split", default="", help="only sequences whose meta split is this (e.g. heldout; E109)")
    ap.add_argument("--tags", default="", help="comma list, one tag per source directory (prefix of output ids)")
    ap.add_argument("--max-seqs", type=int, default=0, help="at most this many, evenly spaced over the selection (E112)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--kernels", default=os.environ.get("LIVE_KERNELS", ""))
    a = ap.parse_args()
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    KV_SIM = os.environ.get("INKLING_KV_SIM", "")
    if KV_SIM:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kvcore"))
        import kvsim
    srcs = a.src.split(",")
    tags = a.tags.split(",") if a.tags else [""] * len(srcs)
    jobs = []
    for d, tag in zip(srcs, tags):
        for f in sorted(os.listdir(d)):
            if f.endswith(".npz") and f.startswith(a.prefix) and ".tmp" not in f:
                jobs.append((os.path.join(d, f), (tag + "-" if tag else "") + f))
    if a.split:
        jobs = [j for j in jobs if json.loads(str(np.load(j[0])["meta"])).get("split", "train") == a.split]
    if a.max_seqs and len(jobs) > a.max_seqs:
        jobs = [jobs[int(i * len(jobs) / a.max_seqs)] for i in range(a.max_seqs)]
    mine = [j for i, j in enumerate(jobs) if i % a.workers == a.worker]
    os.makedirs(a.out, exist_ok=True)
    model, tok = db.load()
    db.install_kernels(model, a.kernels)
    t0, n_tok = time.time(), 0
    gpuguard.check("start")
    for k, (src, name) in enumerate(mine):
        path = os.path.join(a.out, name)
        if os.path.exists(path):
            continue
        z = np.load(src)
        tokens = [int(t) for t in z["tokens"]]
        n = int(z["n_prompt"])
        meta = json.loads(str(z["meta"]))
        cache = make_prompt_cache(model)
        if KV_SIM:      # E112: a simulated quantized KV cache (research/kvcore/kvsim.py)
            cache = kvsim.wrap(cache, KV_SIM)
        taps, tops_i, tops_l = [], [], []
        logits = None
        for s0 in range(0, n, 2048):
            chunk = mx.array([tokens[s0:min(s0 + 2048, n)]])
            logits, captured = prefill_captured(model, chunk, cache)
            taps.append(mx.concatenate([c.reshape(c.shape[-2], c.shape[-1]) for c in captured], axis=-1)
                        .astype(mx.bfloat16))
            mx.eval(taps[-1], logits)
        row = logits[0, -1].astype(mx.float32)
        for t in tokens[n:]:
            lp = row - mx.logsumexp(row, axis=-1, keepdims=True)
            top = mx.argpartition(-lp, TOPK - 1)[:TOPK]
            tops_i.append(top)
            tops_l.append(lp[top])
            res = bg._call_backbone_captured(model, mx.array([[t]], dtype=mx.int32), cache,
                                             capture_layer_ids=TAP_IDS)
            row = res[0][0, -1].astype(mx.float32)
            taps.append(mx.concatenate([c.reshape(1, c.shape[-1]) for c in res[3]], axis=-1).astype(mx.bfloat16))
            mx.async_eval(row, taps[-1], tops_i[-1], tops_l[-1])
        T = len(tokens)
        tap_arr = mx.concatenate(taps, axis=0)[:T]
        np.savez(path + ".tmp.npz", tokens=np.array(tokens, dtype=np.int32), n_prompt=n,
                 taps=np.array(tap_arr.view(mx.uint16)),
                 top_ids=np.array(mx.stack(tops_i).astype(mx.int32)),
                 top_lp=np.array(mx.stack(tops_l).astype(mx.float16)),
                 meta=json.dumps(meta | {"recaptured_from": src}))
        os.replace(path + ".tmp.npz", path)
        n_tok += T - n
        del taps, tops_i, tops_l, tap_arr, cache, logits, row
        gpuguard.settle()
        nres = gpuguard.check(f"w{a.worker} after {name}")
        print(f"[w{a.worker}] {k + 1}/{len(mine)} {name} {n}+{T - n} tok; {n_tok / (time.time() - t0):.0f} "
              f"completion tok/s; gpu resources {nres}", flush=True)


if __name__ == "__main__":
    main()
