#!/usr/bin/env python3
"""Generate distillation data with the target itself: for each prompt, sample a completion as
production samples (temperature 1.0, top-p 0.95) and record, per token, exactly what the drafter
sees and what it should predict.

usage: gen_capture.py PROMPTS.json OUTDIR [--worker i --workers n] [--max-new 1024] [--limit N]

Loads the target the way decode_bench does, with the production kernel stack (tools/live_env.sh;
INKLING_KERNELS-style list via --kernels). Per sequence, OUTDIR/<id>.npz holds:
  tokens   int32 [T]               prompt (chat template) + completion
  n_prompt int                     where the completion starts
  taps     uint16 [T, 4 * 2304]    bf16 bits of the drafter's context row for each token: the target's
                                   hidden states at target_layer_ids (5, 23, 41, 48), concatenated as
                                   oMLX's batch generator hands them to the drafter
  top_ids  int32 [T - n_prompt, 64]  the target's 64 likeliest next tokens after each completion position
  top_lp   float16 [same]          their log-probabilities (temperature 1, unfiltered)
  meta     json: id, split, category, language, reasoning effort, finish
Positions: taps[t] belongs to token t; top_*[i] is the distribution of token n_prompt + i + 1 given
tokens[: n_prompt + i + 1] (i.e. after feeding token n_prompt + i). The first completion token's
distribution (after the prompt) is the last prefill row: top_*[0] predicts tokens[n_prompt]... see
DIST_OFFSET below: we store the row that predicts tokens[n_prompt + i] at index i.
Resumable: existing files are skipped. Long-context prompts (prompt["context_file"]) embed a corpus
excerpt.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import mlx.core as mx  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpuguard  # noqa: E402

TAP_IDS = [5, 23, 41, 48]
TOPK = 64


def sample_top_p(logits, top_p, key):
    """oMLX-style nucleus sampling at temperature 1 on one row of logits (float32)."""
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    order = mx.argsort(-lp, axis=-1)
    sl = mx.take_along_axis(lp, order, axis=-1)
    p = mx.exp(sl)
    before = mx.cumsum(p, axis=-1) - p
    keep = before < top_p
    masked = mx.where(keep, sl, -mx.inf)
    idx = mx.random.categorical(masked, key=key)
    return mx.take_along_axis(order, idx[..., None], axis=-1)[..., 0], lp


def prefill_captured(model, chunk, cache):
    """A prefill chunk with the drafter's layer captures, called the way oMLX's scheduler prefills
    (scheduler.py: model(..., capture_layer_ids=...)), not through bg._call_backbone_captured: that
    is the verify entry point and arms the rotating-cache undo stash and verify-qmm routing, which on a
    2048-row chunk created >150,000 live GPU resources (E31). Returns (logits, captured list)."""
    res = model(chunk, cache=cache, return_hidden=True, capture_layer_ids=TAP_IDS)
    hidden = res.hidden_states
    assert isinstance(hidden, list) and len(hidden) == len(TAP_IDS) + 1, type(hidden)
    return res.logits, hidden[:-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kernels", default=os.environ.get("LIVE_KERNELS", ""))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-settle", action="store_true", help="diagnostics only: never clear MLX's buffer pool")
    a = ap.parse_args()
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    prompts = json.load(open(a.prompts))
    mine = [p for i, p in enumerate(prompts) if i % a.workers == a.worker]
    if a.limit:
        mine = mine[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    model, tok = db.load()
    db.install_kernels(model, a.kernels)
    eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    key = mx.random.key(a.seed * 1000 + a.worker)
    t_start, n_tok = time.time(), 0
    gpuguard.check("start")
    for k, p in enumerate(mine):
        path = os.path.join(a.out, f"{p['id']}.npz")
        if os.path.exists(path):
            continue
        text = p["prompt"]
        if p.get("context_file"):
            text = open(p["context_file"]).read()[p["context_start"]:p["context_end"]] + "\n\n" + text
        effort = p.get("effort", 0.9)
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      reasoning_effort=effort)
        cache = make_prompt_cache(model)
        taps, tops_i, tops_l, out = [], [], [], []
        logits = None
        for s0 in range(0, len(ids), 2048):
            chunk = mx.array([ids[s0:s0 + 2048]])
            logits, captured = prefill_captured(model, chunk, cache)
            taps.append(mx.concatenate([c.reshape(c.shape[-2], c.shape[-1]) for c in captured], axis=-1)
                        .astype(mx.bfloat16))
            mx.eval(taps[-1], logits)
        row = logits[0, -1].astype(mx.float32)
        finish = "length"
        pending = []
        for step in range(a.max_new):
            key, sk = mx.random.split(key)
            nxt, lp = sample_top_p(row, 0.95, sk)
            top = mx.argpartition(-lp, TOPK - 1)[:TOPK]
            tl = lp[top]
            pending.append((nxt, top, tl))
            res = bg._call_backbone_captured(model, nxt.reshape(1, 1).astype(mx.int32), cache,
                                             capture_layer_ids=TAP_IDS)
            row = res[0][0, -1].astype(mx.float32)
            tap = mx.concatenate([c.reshape(1, c.shape[-1]) for c in res[3]], axis=-1).astype(mx.bfloat16)
            taps.append(tap)
            mx.async_eval(row, tap, nxt, top, tl)
            t = int(nxt.item())
            out.append(t)
            if t in eos:
                finish = "stop"
                break
        for nxt, top, tl in pending:
            tops_i.append(top)
            tops_l.append(tl)
        T = len(ids) + len(out)
        tap_arr = mx.concatenate(taps, axis=0)[:T]       # the last sampled token's own row is included
        np.savez(path + ".tmp.npz",
                 tokens=np.array(ids + out, dtype=np.int32), n_prompt=len(ids),
                 taps=np.array(tap_arr.view(mx.uint16)),
                 top_ids=np.array(mx.stack(tops_i).astype(mx.int32)),
                 top_lp=np.array(mx.stack(tops_l).astype(mx.float16)),
                 meta=json.dumps({k2: p[k2] for k2 in ("id", "split", "category", "language") if k2 in p}
                                 | {"effort": effort, "finish": finish}))
        os.replace(path + ".tmp.npz", path)
        n_tok += len(out)
        del taps, tops_i, tops_l, pending, tap_arr, cache, logits, row, res
        if not a.no_settle:
            gpuguard.settle()                            # E31: empty MLX's pool between sequences
        nres = gpuguard.check(f"w{a.worker} after {p['id']}")
        el = time.time() - t_start
        print(f"[w{a.worker}] {k + 1}/{len(mine)} {p['id']} {len(ids)}+{len(out)} tok ({finish}); "
              f"{n_tok / el:.0f} tok/s overall; gpu resources {nres}", flush=True)


if __name__ == "__main__":
    main()
