#!/usr/bin/env python3
"""A batch that holds packed and dense requests, through oMLX's batched MTP verify and its per-row rollback
(loads the model: run it like the other model tests, not while benchmarking).

  source tools/live_env.sh; $OMLX_PY -I tests/test_kvbatch.py
  KVBATCH_CASE=split ...    the same with dense rows only, the long ones held apart by INKLING_KV_SPLIT
  KVBATCH_CASE=all ...      dense rows only, every batch's rows held apart (INKLING_KV_SPLIT=all)

Four requests of 96, 3,000, 120 and 2,600 tokens are prefilled alone (INKLING_KV_PACK_MIN=2048 here, so the two
long ones are packed), merged the way oMLX merges row caches, and run through 12 verify blocks of 3 rows with a
scripted, different accepted count per row and block: `_call_backbone_captured` on the batch, then the batched
rollback as fused_batch does it (`_ragged_trim_rows` around `rollback_speculative_cache`). Every row's logits are
compared with the same row run alone through the same blocks (single-request verify and `mtp_partial_rollback`),
then each row is extracted and decodes 4 single steps. Limits as tests/test_batch.py (the batched path is not
bit-identical to batch 1): worst KL < 0.25, median < 0.01, top-1 agreement >= 90%.
"""
import os
import sys
from pathlib import Path

os.environ["INKLING_KV_FORMAT"] = "fit4"
SPLIT_CASE = os.environ.get("KVBATCH_CASE") in ("split", "all")   # dense rows only, the long ones held apart (INKLING_KV_SPLIT)
os.environ["INKLING_KV_PACK_MIN"] = "1000000" if SPLIT_CASE else "2048"
os.environ["INKLING_KV_SPLIT"] = "all" if os.environ.get("KVBATCH_CASE") == "all" else "1024" if SPLIT_CASE else "0"
sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import mlx.core as mx  # noqa: E402

import decode_bench as db  # noqa: E402

TAPS = [5, 23, 41, 48]
K = 2
LENS = [96, 3000, 120, 2600]


def kl(a, b):
    la = a - mx.logsumexp(a, axis=-1, keepdims=True)
    lb = b - mx.logsumexp(b, axis=-1, keepdims=True)
    fin = mx.isfinite(la) & mx.isfinite(lb)
    return mx.where(fin, mx.exp(la) * (la - lb), 0.0).sum(axis=-1)


def main(blocks=12, steps=4):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.mlx_lm_mtp import fused_batch as fb

    import kvcore
    import kvpack

    model, tok = db.load()
    kernels = os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap,kvpack")
    db.install_kernels(model, kernels if "kvpack" in kernels else kernels + ",kvpack")
    ids = tok.encode((Path(__file__).resolve().parents[1] / "NOTES.md").read_text())
    B = len(LENS)
    start = [i * 9000 for i in range(B)]
    acc = [[(b * (i + 2) + i + b // 3) % (K + 1) for b in range(blocks)] for i in range(B)]

    def prefill(i):
        cache = make_prompt_cache(model)
        for a in range(0, LENS[i], 1024):
            mx.eval(model(mx.array([ids[start[i] + a:start[i] + min(a + 1024, LENS[i])]]), cache=cache))
        return cache

    def block_tokens(i, pos):
        return ids[start[i] + pos:start[i] + pos + K + 1]

    # each row alone
    alone, alone_steps = [], []
    for i in range(B):
        cache, pos, outs = prefill(i), LENS[i], []
        for b in range(blocks):
            res = bg._call_backbone_captured(model, mx.array([block_tokens(i, pos)]), cache, n_confirmed=1, capture_layer_ids=TAPS)
            outs.append(res[0][0, :acc[i][b] + 1].astype(mx.float32))
            mx.eval(outs[-1])
            if acc[i][b] < K:
                assert model.mtp_partial_rollback(cache, acc[i][b], K)
            else:
                bg._clear_rollback(cache)
            pos += acc[i][b] + 1
        alone.append(outs)
        tail = []
        for s in range(steps):
            tail.append(model(mx.array([[ids[start[i] + pos + s]]]), cache=cache)[0, -1].astype(mx.float32))
        mx.eval(tail)
        alone_steps.append(tail)

    # the same rows in one batch
    rows = [prefill(i) for i in range(B)]
    packed_rows = [any(type(c) is kvcore.PackedKV and c.packed for c in rows[i]) for i in range(B)]
    cache = bg._merge_row_caches(rows)
    held = [c for c in cache if type(c) is kvpack.PackedBatch]
    print(f"rows packed after their prefill: {packed_rows}; batch layers holding packed rows: {len(held)}; "
          f"every layer supports oMLX's batched rollback: {all(fb._supports_batch_rollback(c) for c in cache)}")
    pos, got = list(LENS), [[] for _ in range(B)]
    for b in range(blocks):
        inputs = mx.array([block_tokens(i, pos[i]) for i in range(B)])
        res = bg._call_backbone_captured(model, inputs, cache, n_confirmed=1, capture_layer_ids=TAPS)
        accepted = [acc[i][b] for i in range(B)]
        for i in range(B):
            got[i].append(res[0][i, :accepted[i] + 1].astype(mx.float32))
        mx.eval(got)
        with fb._ragged_trim_rows(cache, accepted, K):
            model.rollback_speculative_cache(cache, res[2], accepted, K + 1)
        bg._clear_rollback(cache)
        pos = [p + a + 1 for p, a in zip(pos, accepted)]
    worst, agree, n, kls = 0.0, 0, 0, []
    per_row = []
    for i in range(B):
        w = 0.0
        for a, g in zip(alone[i], got[i]):
            k = kl(a, g)
            kls += k.tolist()
            w = max(w, float(k.max().item()))
            agree += int((mx.argmax(a, axis=-1) == mx.argmax(g, axis=-1)).sum().item())
            n += a.shape[0]
        per_row.append(w)
        worst = max(worst, w)
    # each row extracted from the batch decodes on alone
    step_kl = []
    for i in range(B):
        row = [c.extract(i) for c in cache]
        for s in range(steps):
            out = model(mx.array([[ids[start[i] + pos[i] + s]]]), cache=row)[0, -1].astype(mx.float32)
            step_kl.append(float(kl(alone_steps[i][s], out).item()))
            agree += int(mx.argmax(alone_steps[i][s]).item() == mx.argmax(out).item())
            n += 1
    kls += step_kl
    med = sorted(kls)[len(kls) // 2]
    worst = max(worst, max(step_kl))
    print(f"{B} rows ({LENS} tokens) x {blocks} verify blocks + {steps} decode steps, in a batch vs alone: worst KL {worst:.2e} "
          f"(per row {' '.join(f'{w:.1e}' for w in per_row)}; decode steps {max(step_kl):.1e}), median KL {med:.2e}, top-1 agree {agree}/{n}")
    ok = worst < 0.25 and med < 0.01 and agree >= 0.9 * n and len(held) == 8 and packed_rows == ([False] * 4 if SPLIT_CASE else [False, True, False, True])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
