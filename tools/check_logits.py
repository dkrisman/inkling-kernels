#!/usr/bin/env python3
"""Teacher-forced fidelity check: same token sequence through stock and patched models.

Each variant runs in its own subprocess (kernels patch module globals) and saves
per-step log-probabilities; the parent reports top-1 agreement, mean/max KL and
max |dlogprob| of the reference token. A stock-vs-stock run gives the noise floor.

  $OMLX_PY -I tools/check_logits.py --kernels loopmix
"""

import argparse
import os
import subprocess
import sys
import tempfile

PROMPT = "Write a Python function that merges overlapping intervals, then explain its complexity."


def child(kernels, steps, seq_file, out_file, prompt=PROMPT):
    sys.path[:0] = [(_root := os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), _root + "/experiments", _root + "/tools"]
    import mlx.core as mx
    import numpy as np
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = db.load()
    db.install_kernels(model, "" if kernels == "PREFILL" else kernels)
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    cache = make_prompt_cache(model)
    logits = model(mx.array([ids]), cache=cache)[:, -1, :]
    if os.path.exists(seq_file):
        seq = np.load(seq_file).tolist()
    else:  # first run defines the sequence (greedy)
        seq = None
    rows, out_seq = [], []
    if kernels == "PREFILL" and seq is not None:
        # same tokens as one batched forward: the stock model's own kernel-path variation
        full = mx.array([ids + seq[: steps - 1]])
        lg = model(full, cache=make_prompt_cache(model))[0, len(ids) - 1 :, :]
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        np.save(out_file, np.array(lp.astype(mx.float32)))
        return
    for i in range(steps):
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        rows.append(np.array(lp.astype(mx.float32))[0])
        t = seq[i] if seq is not None else int(mx.argmax(logits, axis=-1).item())
        out_seq.append(t)
        logits = model(mx.array([[t]]), cache=cache)[:, -1, :]
    if seq is None:
        np.save(seq_file, np.array(out_seq))
    np.save(out_file, np.stack(rows).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="")
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--child", nargs=3)
    ap.add_argument("--prompt", default=PROMPT, help="user message (default: the intervals prompt)")
    ap.add_argument("--seq-text", help="teacher-force this text (tokenized) instead of stock's greedy output")
    ap.add_argument("--out", help="keep the per-step arrays in this (new or empty) folder")
    ap.add_argument("--also", action="append", default=[], metavar="LABEL=KERNELS[|ENV=V ...]",
                    help="another patched variant against the same stock runs (e.g. 'noups=loopmix,moe|INKLING_LOOPMIX_UPS=0')")
    ap.add_argument("--spikes", type=int, default=0, help="print the N worst positions per variant")
    a = ap.parse_args()
    if a.child:
        return child(a.kernels, a.steps, a.child[1], a.child[2], a.prompt)
    import numpy as np
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        assert not os.listdir(a.out), f"{a.out} is not empty"
        d = a.out
    else:
        d = tempfile.mkdtemp(prefix="logits-", dir=os.environ.get("TMPDIR"))
    seq = os.path.join(d, "seq.npy")
    if a.seq_text:
        import glob
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-oQ4e-mtp/snapshots/*"))[0])
        toks = tk.encode(a.seq_text, add_special_tokens=False)[: a.steps]
        np.save(seq, np.array(toks))
        a.steps = len(toks)
    files = {}
    runs = [("stock_a", "", {}), ("stock_b", "", {}), ("prefill", "PREFILL", {}), ("patched", a.kernels, {})]
    for spec in a.also:
        label, rest = spec.split("=", 1)
        k, _, envs = rest.partition("|")
        runs.append((label, k, dict(e.split("=", 1) for e in envs.split())))
    for name, k, env in runs:
        files[name] = os.path.join(d, f"{name}.npy")
        p = subprocess.run([sys.executable, "-I", __file__, "--kernels", k, "--steps", str(a.steps),
                            "--child", "x", seq, files[name], "--prompt", a.prompt], capture_output=True, text=True,
                           env={**os.environ, **env})
        if p.returncode:
            sys.exit(p.stderr[-2000:])
    ref = np.load(files["stock_a"])
    tokens = np.load(seq)
    pr = np.exp(ref)

    def kl_of(x):
        ok = np.isfinite(ref) & np.isfinite(x)
        return np.where(ok, pr * (np.where(ok, ref, 0) - np.where(ok, x, 0)), 0).sum(-1)

    kl_pf = kl_of(np.load(files["prefill"]))
    for name, _, _ in runs[1:]:
        x = np.load(files[name])
        top1 = (x.argmax(-1) == ref.argmax(-1)).mean()
        kl = kl_of(x)
        dref = np.abs(x[np.arange(len(tokens)), tokens] - ref[np.arange(len(tokens)), tokens])
        print(f"{name:<8} vs stock: top-1 agree {100 * top1:.1f}%, KL mean {kl.mean():.2e} max {kl.max():.2e}, "
              f"|dlogp(ref token)| mean {dref.mean():.2e} max {dref.max():.2e}, KL median {np.median(kl):.2e}, "
              f"positions over 0.1: {int((kl > 0.1).sum())}", flush=True)
        if a.spikes and name not in ("stock_b", "prefill"):
            for i in np.argsort(-kl)[: a.spikes]:
                print(f"           pos {i}: KL {kl[i]:.3f} (stock prefill path {kl_pf[i]:.3f}), stock top prob "
                      f"{pr[i].max():.3f}, top-1 {'same' if x[i].argmax() == ref[i].argmax() else 'differs'}")


if __name__ == "__main__":
    main()
