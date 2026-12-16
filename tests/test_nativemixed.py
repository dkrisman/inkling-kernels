#!/usr/bin/env python3
"""nativepre's INKLING_NATIVE_MIXED: a verify block of greedy and sampled requests, read by the host once.
No model: random logits on the CPU, oMLX's own acceptance functions.

- the rewrite of oMLX's batched step applies to this oMLX's text, compiles, and is refused for another text;
- a greedy row's result is the one oMLX's row path computes (accepted count, targets, drafts);
- a sampled row's result is the one ``_verify_stochastic`` and ``_settled_verify`` give, draw for draw, when the
  rows are taken in the same order from the same seed;
- the counts and anchors handed to the predraft are each row's committed count and last emitted token;
- a sampled row that has to be drawn again densely discards the predraft (forced: random logits never need it);
- without a drafter nothing is queued.

  $OMLX_PY -I tests/test_nativemixed.py
"""
import inspect
import random
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/omlx_hook"]
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402
from omlx.patches.mlx_lm_mtp import fused_batch as fb  # noqa: E402
from omlx.utils.sampling import make_sampler  # noqa: E402

import nativepre  # noqa: E402

PASSED = FAILED = 0
V = 512


def check(name, ok, note=""):
    global PASSED, FAILED
    if ok:
        PASSED += 1
    else:
        FAILED += 1
        print(f"FAIL {name} {note}")


def row_batch(temp):
    sampler = make_sampler(temp=temp, top_p=0.95) if temp else None
    return SimpleNamespace(samplers=[sampler], fallback_sampler=None, logits_processors=[None])


def block(rng, temps, depth, peaked):
    """Rows of a verify block: logits [B, depth + 1, V], each row's next token and drafts, and for a sampled row
    the draft distribution its drafts were drawn from."""
    rows, inputs = [], []
    logits = mx.random.normal((len(temps), depth + 1, V)) * (6.0 if peaked else 1.5)
    top = mx.argmax(logits, axis=-1).tolist()
    for i, temp in enumerate(temps):
        drafts = [top[i][j] if rng.random() < 0.6 else rng.randrange(V) for j in range(depth)]
        q = mx.random.normal((depth, V)) * 2.0
        q = q - mx.logsumexp(q, axis=-1, keepdims=True)
        state = SimpleNamespace(uid=i, drafts=mx.array(drafts, dtype=mx.int32), draft_accept_lps=None if not temp else [q[j] for j in range(depth)])
        rows.append((i, row_batch(temp), state))
        inputs.append(mx.array([rng.randrange(V)] + drafts, dtype=mx.int32))
    return rows, logits, mx.stack(inputs)


class Drafter:
    def __init__(self):
        self.items, self.discarded = None, 0

    def predraft_batch(self, items):
        self.items = [(int(count.item()), int(anchor.item())) for _, _, _, count, anchor in items]
        return True

    def discard_predraft(self):
        self.discarded += 1


def reference(rows, logits, depth, seed):
    """What oMLX's row path computes for each row, in row order."""
    mx.random.seed(seed)
    out, exact = [], []
    for i, (_, row, state) in enumerate(rows):
        lp = bg._logprobs(logits[i])
        if bg._is_greedy(row):
            targets = bg._greedy_targets(lp)
            matches = (targets[:depth] == state.drafts.astype(mx.int32)).astype(mx.int32)
            m = mx.cumprod(matches).sum().reshape(1)
            out.append(mx.concatenate([m, targets, state.drafts.astype(mx.int32)]).tolist())
            exact.append(1)
        else:
            packet = bg._verify_stochastic(bg._resolve_sampler(row), lp, state.drafts, state.draft_accept_lps)
            out.append(packet)
            exact.append(None)
    host = [p if isinstance(p, list) else p.tolist() for p in out]
    return host


def test_rewrite():
    src = textwrap.dedent(inspect.getsource(fb._advance_group.__wrapped__ if hasattr(fb._advance_group, "__wrapped__") else fb._advance_group))
    new = nativepre._mixed_rewrite(src)
    check("the batched step's text takes the rewrite", new is not None and "_ik_mixed_verify" in new)
    if new is not None:
        try:
            compile(new, "<mixed>", "exec")
            check("the rewritten step compiles", True)
        except SyntaxError as exc:
            check("the rewritten step compiles", False, exc)
        check("only the row path and the adoption's results change", new.count("mx.eval(logits, hidden)") == 1
              and len(new.splitlines()) - len(src.splitlines()) == 7, len(new.splitlines()) - len(src.splitlines()))
    check("another text is refused", nativepre._mixed_rewrite(src.replace("mx.eval(logits, hidden)", "mx.eval(logits)")) is None)


def test_results():
    rng = random.Random(11)
    redrawn = 0
    for trial in range(60):
        depth = rng.choice([1, 2, 2, 3])
        temps = [rng.choice([0.0, 0.0, 1.0, 0.7]) for _ in range(rng.randrange(2, 9))]
        if len(set(bool(t) for t in temps)) == 1:
            temps[0] = 0.0 if temps[0] else 1.0                     # a block of both kinds
        mx.random.seed(100 + trial)
        rows, logits, inputs = block(rng, temps, depth, peaked=trial % 3 == 0)
        mx.eval(logits, inputs)
        want = reference(rows, logits, depth, 5000 + trial)
        drafter = Drafter()
        captured = [mx.zeros((len(rows), depth + 1, 4))]
        mx.random.seed(5000 + trial)
        greedy_results, sampled_results, predrafted = nativepre._mixed_verify(drafter, rows, logits, inputs, captured, depth)
        ok_g = ok_s = True
        settled = all(w[-1] for w, t in zip(want, temps) if t)
        for i, temp in enumerate(temps):
            if not temp:
                ok_g &= greedy_results[i] == want[i] and sampled_results[i] is None
            elif settled:                                           # no dense redraw: the same draws, in the same order
                ok_s &= sampled_results[i] == want[i][:-1] and greedy_results[i] is None
            else:
                ok_s &= greedy_results[i] is None and len(sampled_results[i]) == 2 * depth + 2
        check("greedy rows: the row path's result", ok_g, (trial, temps))
        check("sampled rows: the row path's result", ok_s, (trial, temps))
        if not settled:
            redrawn += 1
            check("a row drawn again discards the predraft", not predrafted and drafter.discarded == 1, trial)
            continue
        check("the predraft is queued", predrafted and drafter.discarded == 0, trial)
        counts, anchors = [], []
        for i, temp in enumerate(temps):
            if not temp:
                m = greedy_results[i][0]
                counts.append(m + 1)
                anchors.append(greedy_results[i][1 + m])            # the target at the first rejected position, or the bonus
            else:
                m = sampled_results[i][0]
                counts.append(m + 1)
                anchors.append(sampled_results[i][depth + 1 + m] if m < depth else sampled_results[i][2 * depth + 1])
        check("the predraft's counts and anchors", drafter.items == list(zip(counts, anchors)), (trial, drafter.items, counts, anchors))
        mx.random.seed(5000 + trial)
        g2, s2, p2 = nativepre._mixed_verify(None, rows, logits, inputs, captured, depth)
        check("without a drafter: the same results, nothing queued", g2 == greedy_results and s2 == sampled_results and not p2, trial)


def test_redraw():
    """A sampled row whose packet is not valid (oMLX's nucleus shortcut says so through the packet's last element)
    is drawn again densely by ``_settled_verify``; the predraft built from the first draw is discarded."""
    rng = random.Random(5)
    stock = bg._verify_stochastic
    for trial in range(8):
        depth = 2
        temps = [1.0, 0.0, 1.0, 0.0, 0.7][: 3 + trial % 3]
        mx.random.seed(300 + trial)
        rows, logits, inputs = block(rng, temps, depth, peaked=False)
        calls = [0]

        def invalid_first(sampler, lp, drafts, q):
            calls[0] += 1
            packet = stock(sampler, lp, drafts, q)
            return mx.concatenate([packet[:-1], mx.zeros((1,), dtype=packet.dtype)]) if calls[0] == 1 else packet

        bg._verify_stochastic = invalid_first
        try:
            drafter = Drafter()
            g, s, predrafted = nativepre._mixed_verify(drafter, rows, logits, inputs, [mx.zeros((len(rows), depth + 1, 4))], depth)
        finally:
            bg._verify_stochastic = stock
        check("redraw: the predraft is discarded", not predrafted and drafter.discarded == 1 and drafter.items is not None, trial)
        check("redraw: every row has its result", all((x is None) != (y is None) for x, y in zip(g, s))
              and all(len(y) == 2 * depth + 2 and 0 <= y[0] <= depth for y in s if y is not None)
              and all(len(x) == 2 * depth + 2 for x in g if x is not None), (trial, g, s))


test_rewrite()
test_results()
test_redraw()
print(f"{PASSED} passed, {FAILED} failed")
sys.exit(1 if FAILED else 0)
