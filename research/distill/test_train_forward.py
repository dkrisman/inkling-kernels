#!/usr/bin/env python3
"""D0: the training-mode forward (dspark_train.py) against oMLX's own drafter on the same weights.

  source tools/live_env.sh; ~/.local/share/uv/tools/omlx/bin/python -I research/distill/test_train_forward.py

Loads the target (production kernels) and the Intuit DSpark drafter unquantized, captures the taps of
1,500 tokens of real text, and for anchors p = 64, 700, 1400 (the last past the 1023-token window)
seeds oMLX's DFlashDrafter with the taps of tokens 0..p-1, drafts greedily from anchor tokens[p] and
records its step logits (base + Markov) for draft positions 1-3. The training forward, teacher-forced
with the same previous tokens, must give the same logits up to bf16 noise (it folds the Markov bias
differently and dequantizes the LM head instead of a quantized matmul).
"""
import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx.core as mx  # noqa: E402

import decode_bench as db  # noqa: E402
from dspark_train import DraftTrainer  # noqa: E402

W_INTUIT = os.path.expanduser("~/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors")


def load_drafter(target):
    import json
    from omlx.patches.inkling2 import dspark as DS
    cfg = DS.Inkling2DSparkConfig.from_target_config(json.loads((Path(db.MODEL) / "config.json").read_text()))
    m = DS.Inkling2DSparkModel(cfg)
    m.load_weights(list(mx.load(W_INTUIT).items()), strict=True)
    mx.eval(m.parameters())
    m.bind(target)
    return m, DS.wrap_inkling2_dspark(m, db.MODEL, depth=3, fixed=True)


def main():
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.speculative.dflash import selection
    target, tok = db.load()
    db.install_kernels(target, os.environ.get("LIVE_KERNELS", ""))
    m, drafter = load_drafter(target)
    ids = tok.encode((REPO / "NOTES.md").read_text())[:1500]
    cache = make_prompt_cache(target)
    caps = []
    for s0 in range(0, len(ids), 512):
        res = bg._call_backbone_captured(target, mx.array([ids[s0:s0 + 512]]), cache,
                                         capture_layer_ids=list(drafter.target_layer_ids))
        caps.append(res[3])
        mx.eval(res[3])
    per_layer = [mx.concatenate([c[i] for c in caps], axis=1) for i in range(4)]   # each [1, T, H]
    taps = mx.concatenate(per_layer, axis=-1)[0].astype(mx.bfloat16)               # [T, 4H]
    tokens = mx.array(ids, dtype=mx.int32)
    rec = {}
    orig_sel = selection.select_markov

    def sel(markov, logits, anchors, samplers):
        orig_step = markov.apply_step_logits
        steps, prevs = [], []

        def step(base, prev):
            out = orig_step(base, prev)
            steps.append(out)
            prevs.append(prev)
            return out
        markov.apply_step_logits = step
        try:
            res = orig_sel(markov, logits, anchors, samplers)
        finally:
            markov.apply_step_logits = orig_step
        rec["steps"], rec["prevs"] = steps, prevs
        return res
    selection.select_markov = sel
    trainer = DraftTrainer(m, target)
    worst = {}
    for k, p in enumerate((64, 700, 1400)):
        uid = 1000 + k
        state = types.SimpleNamespace(uid=uid, draft_sampler=None, depth=3, controller=None, stats=None,
                                      drafts=None, draft_accept_lps=None)
        drafter.seed(uid, [x[:, :p] for x in per_layer])
        drafter.draft([(None, state, None, mx.array([ids[p]]), None)])
        ref = mx.stack([s[0] for s in rec["steps"][:3]])                          # [3, V]
        prev = [ids[p]] + [int(x.item()) for x in rec["prevs"][1:3]]
        mx.eval(ref)
        # training forward on the same context and the same previous tokens
        ctx = trainer.context_kv(taps[:p + 8])
        dh = trainer.block_hidden(ctx, tokens, [p], p + 8)
        lat = trainer.markov_latents(taps, dh, [p], mx.array([prev], dtype=mx.int32), 3)
        got = trainer.logits_on(dh, lat)[0]                                         # [3, V]
        fin = mx.isfinite(ref) & mx.isfinite(got)
        d = mx.where(fin, mx.abs(ref - got), 0).max().item()
        lr = ref - mx.logsumexp(ref, axis=-1, keepdims=True)
        lg = got - mx.logsumexp(got, axis=-1, keepdims=True)
        kl = mx.where(fin, mx.exp(lr) * (lr - lg), 0).sum(axis=-1)
        top = (mx.argmax(ref, axis=-1) == mx.argmax(got, axis=-1)).tolist()
        print(f"anchor {p:>4}: max |logit diff| {d:.3f} (|logits| {mx.abs(mx.where(fin, ref, 0)).max().item():.1f}), "
              f"KL per position {[f'{x:.1e}' for x in kl.tolist()]}, top-1 equal {top}")
        worst[p] = (d, max(kl.tolist()), all(top))
        drafter.release([uid])
    ok = all(kl < 2e-3 and t for _, kl, t in worst.values())
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
