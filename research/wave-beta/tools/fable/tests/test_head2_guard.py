#!/usr/bin/env python3
"""Which requests the two-stage head takes (head2._eligible), checked without a GPU or a server.

  ~/.local/share/uv/tools/omlx/bin/python -I tests/test_head2_guard.py

The head engages only for one sampled request whose target filter is exactly top-p and that has
no logits processors: oMLX's own _nucleus_verify_eligible, which the acceptance kernel uses too.
The server-side check is in ab-head2-guard/ (a sampled and a greedy request, counts in the log).
"""
import os
import sys
import types
from pathlib import Path

REPO = Path(os.environ.get("FABLE_REPO") or Path(__file__).resolve().parent.parent / "kernels")
sys.path.insert(0, str(REPO))
os.environ.setdefault("INKLING_HEAD2", "4096")
import head2 as H2  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

VOCAB = 201024


def sampler(**kw):
    s = types.SimpleNamespace(temp=1.0, top_p=0.95, top_k=0, min_p=0.0, xtc_probability=0.0,
                              _mtp_sampling_logits=object())
    s.__dict__.update(kw)
    return s


def gen(s, procs=None, uids=(0,)):
    return types.SimpleNamespace(uids=list(uids), samplers=[s], fallback_sampler=None,
                                 logits_processors=[procs] if procs else None)


CASES = [
    ("temperature 1, top-p 0.95", gen(sampler()), True),
    ("temperature 0.6, top-p 0.9", gen(sampler(temp=0.6, top_p=0.9)), True),
    ("greedy", gen(sampler(temp=0.0)), False),
    ("top-p off", gen(sampler(top_p=1.0)), False),
    ("top-k 40", gen(sampler(top_k=40)), False),
    ("min-p 0.05", gen(sampler(min_p=0.05)), False),
    ("XTC", gen(sampler(xtc_probability=0.5)), False),
    ("a logits processor", gen(sampler(), procs=[lambda tokens, logits: logits]), False),
    ("two requests in the batch", gen(sampler(), uids=(0, 1)), False),
    ("a sampler without oMLX's metadata", gen(types.SimpleNamespace(temp=1.0, top_p=0.95)), False),
]
failed = False
for name, g, want in CASES:
    got = H2._eligible(bg, g, VOCAB)
    failed |= got != want
    print(f"{'ok  ' if got == want else 'FAIL'} {name:<36} two-stage head: {'yes' if got else 'no'}")
print("FAIL" if failed else "PASS")
sys.exit(1 if failed else 0)
