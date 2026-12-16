#!/usr/bin/env python3
"""startdirect (INKLING_START_DIRECT): a request's first block is drafted from its prompt, without oMLX's
one-token forward. No model: oMLX's own batch generator module, a stand-in drafter and rows on the CPU.

- a row that qualifies gets the state a cycle leaves that emitted one token: the first token queued (once, as
  "init") and not run through the model, `next_main` that token, the chain fields as oMLX's start sets them, and
  one draft job with no captured rows and the first token as the anchor; oMLX's start is not called and the
  row's cache is not touched;
- the prompt's length is taken without the tokens already handed out (a request alone has its first token out);
- left to oMLX's start, each counted: a forward already made, no first token, no block drafter, a depth
  controller, logits processors, a cluster, a first token on a commit boundary, no drafter context, a context that
  does not end at the prompt's last position;
- a row without a known position (the drafter does not count positions for it) starts directly;
- the state is one oMLX takes for the row, and its hand back to the ordinary step reads the queued token;
- an oMLX whose batch generator lacks a name the module uses, or whose start reads differently, is refused.

  $OMLX_PY -I tests/test_startdirect.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/omlx_hook"]
import os  # noqa: E402

os.environ["INKLING_START_DIRECT"] = "1"
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

import startdirect  # noqa: E402

PASS, FAIL = [0], [0]


def check(name, ok, detail=""):
    (PASS if ok else FAIL)[0] += 1
    if not ok:
        print(f"FAIL {name} {detail}")


class Drafter:
    """What the module reads of oMLX's block drafter: the rows' queued context, and draft()."""

    def __init__(self, adaptive=False):
        self._rows, self.jobs, self.adaptive, self.depth = {}, [], adaptive, 7
        self.target_layer_ids = [1]

    def draft(self, jobs):
        self.jobs.append(list(jobs))
        for _gb, state, _captured, committed, _prev in jobs:
            state.drafts = mx.array([11, 12], dtype=mx.uint32)
            state.draft_accept_lps = []


class Sampler:
    temp = 0.0

    def __call__(self, lp):
        return mx.argmax(lp, axis=-1)


class Matcher:
    def advance(self, token):
        return False


STOCK = []


def model(drafter, depth=2, **kw):
    return SimpleNamespace(_omlx_drafter=drafter, _omlx_mtp_chain=True, _omlx_mtp_depth=depth, **kw)


def row(m, uid=7, prompt=20, emitted=0, main=42, procs=None, next_tokens=True):
    tokens = list(range(100, 100 + prompt)) + [main] * emitted
    cache = [object(), object()]
    r = SimpleNamespace(model=m, uids=[uid], prompt_cache=cache, tokens=[tokens], samplers=[Sampler()],
                        fallback_sampler=None, logits_processors=[procs or []], stop_sequences=[None],
                        max_tokens=[100], _next_tokens=mx.array([main], dtype=mx.uint32) if next_tokens else None,
                        _next_logprobs=[mx.zeros(8)], _token_context=[None], _num_tokens=[emitted],
                        _matchers=[Matcher()], prefill_step_size=512)
    r._cache0 = list(cache)
    return r


def context(drafter, uid=7, end=20, pending=1):
    drafter._rows[uid] = SimpleNamespace(pending=[mx.zeros((1, 3, 4))] * pending, pending_len=3 * pending, end=end,
                                         restored=None)


def fake_stock(gen_batch, *, verify_result=None, priming_offset=None):
    STOCK.append((gen_batch.uids[0], verify_result is not None))


bg._post_init_mtp = fake_stock
startdirect.LOG_EVERY = 0
startdirect.install(bg)
start = bg._post_init_mtp
check("installed", getattr(start, "_ik_start_direct", False))
startdirect.install(bg)
check("installed once", bg._post_init_mtp is start)


def test_direct():
    for emitted in (0, 1):
        d = Drafter()
        m = model(d)
        context(d)
        r = row(m, emitted=emitted)
        STOCK.clear()
        start(r)
        st = getattr(r, "_omlx_mtp_state", None)
        check("a state", st is not None, emitted)
        if st is None:
            continue
        check("oMLX's start not called", not STOCK)
        check("uid", st.uid == 7)
        check("chain fields", st.chain is True and st.depth == 2 and st.head_clone is False and st.mtp_cache == [])
        check("no controller", st.controller is None and not st.copy_drafts)
        q = list(st.queue)
        check("the first token queued once", len(q) == 1 and q[0][0] == 42 and q[0][2] == "init", q)
        check("its logprobs", q[0][1] is r._next_logprobs[0])
        check("next_main is the first token", st.next_main.tolist() == [42] and st.next_main.dtype == mx.uint32)
        check("one draft job", len(d.jobs) == 1 and len(d.jobs[0]) == 1)
        gb, jstate, captured, committed, prev = d.jobs[0][0]
        check("the job", gb is r and jstate is st and captured is None and prev is None and committed.tolist() == [42])
        check("drafts", st.drafts.tolist() == [11, 12])
        check("the cache as it was", r.prompt_cache == r._cache0 and all(a is b for a, b in zip(r.prompt_cache, r._cache0)))
        check("tokens as they were", len(r.tokens[0]) == 20 + emitted and r._num_tokens[0] == emitted)
        check("oMLX takes the state", bg._mtp_state_valid_for_batch(r, st))


def test_stock():
    def case(name, reason, build):
        d = Drafter()
        m, r, kw = build(d)
        STOCK.clear()
        before = startdirect.STATS.get(reason, 0)
        start(r, **kw)
        check(name + ": oMLX's start", len(STOCK) == 1, STOCK)
        check(name + ": no state made here", getattr(r, "_omlx_mtp_state", None) is None and not d.jobs)
        check(name + ": counted", startdirect.STATS.get(reason, 0) == before + 1, startdirect.STATS)

    def plain(d, **kw):
        m = model(d)
        context(d)
        return m, row(m, **kw), {}

    def forward_made(d):
        m, r, _ = plain(d)
        return m, r, {"verify_result": (None, None, None, None)}

    def no_drafter(d):
        m = SimpleNamespace(_omlx_mtp_chain=True, _omlx_mtp_depth=2)
        return m, row(m), {}

    def controller(d):
        d.adaptive = True
        return plain(d)

    def cluster(d):
        m = model(d, _omlx_cluster_mtp=SimpleNamespace(is_leader=True))
        context(d)
        return m, row(m), {}

    def boundary(d):
        m = model(d, _omlx_mtp_commit_align=21)       # the first token is token 21
        context(d)
        return m, row(m), {}

    def no_context(d):
        m = model(d)
        return m, row(m), {}

    def empty_context(d):
        m = model(d)
        context(d, pending=0)
        return m, row(m), {}

    def elsewhere(d):
        m = model(d)
        context(d, end=19)
        return m, row(m), {}

    def no_chain(d):
        m = SimpleNamespace(_omlx_drafter=d)
        context(d)
        return m, row(m), {}

    case("forward already made", "stock: forward already made", forward_made)
    case("no first token", "stock: no first token", lambda d: plain(d, next_tokens=False))
    case("no block drafter", "stock: no block drafter", no_drafter)
    case("depth controller", "stock: depth controller", controller)
    case("logits processors", "stock: logits processors", lambda d: plain(d, procs=[lambda t, x: x]))
    case("cluster", "stock: cluster", cluster)
    case("commit boundary", "stock: first token on a commit boundary", boundary)
    case("no drafter context", "stock: no drafter context", no_context)
    case("empty drafter context", "stock: no drafter context", empty_context)
    case("context ends elsewhere", "stock: drafter context ends elsewhere", elsewhere)
    case("no chain", "stock: no chain", no_chain)


def test_edges():
    # a depth of one needs no controller whatever the drafter says
    d = Drafter(adaptive=True)
    m = model(d, depth=1)
    context(d)
    r = row(m)
    STOCK.clear()
    start(r)
    check("depth 1", not STOCK and r._omlx_mtp_state.depth == 1)
    # a boundary elsewhere does not matter; one token later it is the cycle's own business
    d = Drafter()
    m = model(d, _omlx_mtp_commit_align=22)
    context(d)
    r = row(m)
    STOCK.clear()
    start(r)
    check("boundary one token on", not STOCK and getattr(r, "_omlx_mtp_state", None) is not None)
    # a request alone, first token out: the prompt is one shorter than the tokens
    d = Drafter()
    m = model(d, _omlx_mtp_commit_align=21)
    context(d)
    r = row(m, emitted=1)
    STOCK.clear()
    start(r)
    check("boundary, first token out", len(STOCK) == 1)
    d = Drafter()
    m = model(d)
    context(d, end=21)                                  # the context would end with the first token itself
    r = row(m, emitted=1)
    STOCK.clear()
    start(r)
    check("context end, first token out", len(STOCK) == 1)
    # a row whose position the drafter does not know
    d = Drafter()
    m = model(d)
    context(d, end=None)
    r = row(m)
    STOCK.clear()
    start(r)
    check("no known position", not STOCK and getattr(r, "_omlx_mtp_state", None) is not None)
    # the first token as oMLX's hand back to the ordinary step reads it: the head of the queue
    st = r._omlx_mtp_state
    check("queue head is the next token to hand out", st.queue[0][0] == int(r._next_tokens.item()))


def test_refused():
    import types

    for name in startdirect.NEEDS:
        fake = types.SimpleNamespace(**{k: getattr(bg, k) for k in dir(bg) if not k.startswith("__")})
        fake.__file__ = bg.__file__
        fake._post_init_mtp = fake_stock
        delattr(fake, name)
        try:
            startdirect.install(fake)
            check(f"refused without {name}", False)
        except RuntimeError as exc:
            check(f"refused without {name}", name in str(exc), exc)
    import tempfile

    with open(bg.__file__, encoding="utf-8") as f:
        text = f.read()
    for line in startdirect.BRANCH:
        check("oMLX's start has the line", text.count(line) >= 1, line)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            tmp.write(text.replace(line, "pass"))
        fake = types.SimpleNamespace(**{k: getattr(bg, k) for k in dir(bg) if not k.startswith("__")})
        fake.__file__ = tmp.name
        fake._post_init_mtp = fake_stock
        try:
            startdirect.install(fake)
            check("refused for another text", False)
        except RuntimeError as exc:
            check("refused for another text", "no longer" in str(exc), exc)
        check("left as it was", fake._post_init_mtp is fake_stock)
        os.unlink(tmp.name)


test_direct()
test_stock()
test_edges()
test_refused()
print(f"{PASS[0]} passed, {FAIL[0]} failed")
sys.exit(1 if FAIL[0] else 0)
