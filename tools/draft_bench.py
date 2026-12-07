#!/usr/bin/env python3
"""DSpark drafter alone, at the server's MTP shape (fixed depth 2, temp 1.0, top_p 0.95).

Seeds oMLX's real drafter from a prompt's layer captures, then runs server-shaped cycles:
3-row verify forward with captures -> predraft(count, anchor) -> adopt. Only the predraft is
timed: host build (call -> return) and synced total (call -> proposals and q ready).

  $OMLX_PY -I tools/draft_bench.py [--kernels ...] [--stub X,...]
      [--draft OPTS]

--stub removes one part to price it (the rest of the predraft is unchanged):
  sample  draft sampling without top-p (temperature softmax only)
  markov  Markov head returns the base logits (no RNN step, no fold matmul)
  head    LM head replaced by a near-free op of the same output shape
--draft OPTS applies draftfuse/draftq options (as INKLING_DRAFT would in the server).
"""

import argparse
import os
import statistics as st
import sys
import time
import types
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools"]
import decode_bench as db  # noqa: E402

GEN_BATCH = object()   # predraft samples only when it has a batch; the sampler comes from state
PROMPT = ("Explain how a hash map handles collisions, then write a short Python word counter "
          "with tests and a command line interface. ") * 24


def activate_draft(opts):
    """INKLING_DRAFT semantics: draftfuse for 'fuse', draftq for its own options."""
    on = [o for o in opts.split(",") if o]
    if "fuse" in on:
        import draftfuse
        draftfuse.activate()
    rest = [o for o in on if o != "fuse"]
    if rest:
        import draftq
        draftq.activate(",".join(rest))


def setup(kernels, draft_opts="", temp=1.0):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.utils.sampling import make_sampler

    model, tok = db.load()
    db.install_kernels(model, kernels)
    if draft_opts:
        activate_draft(draft_opts)
    from omlx.patches.inkling2.dspark import load_inkling2_dspark_drafter
    drafter = load_inkling2_dspark_drafter(db.MODEL, model, depth=2, fixed=True)
    bg._is_greedy = lambda gb: temp == 0
    state = types.SimpleNamespace(uid=0, draft_sampler=make_sampler(temp=temp, top_p=0.95),
                                  depth=2, controller=None, stats=None, drafts=None,
                                  draft_accept_lps=None)
    ids = tok.encode(PROMPT)
    cache = make_prompt_cache(model)
    res = bg._call_backbone_captured(model, mx.array([ids]), cache,
                                     capture_layer_ids=drafter.target_layer_ids)
    mx.eval(res[0], res[3])
    drafter.seed(state.uid, res[3])
    # one committed draft() so the cohort rings exist, as after the server's first cycle
    drafter.draft([(None, state, None, mx.array([ids[-1]]), None)])
    mx.eval(state.drafts)
    return model, drafter, state, cache, bg


class Cycler:
    """Server-shaped cycles; verify inputs are the drafts themselves, 2 rows always commit
    (the drafter's shapes do not depend on acceptance)."""

    def __init__(self, model, drafter, state, cache, bg):
        self.m, self.d, self.s, self.c, self.bg = model, drafter, state, cache, bg
        self.anchor = 1000

    def verify(self):
        drafts = [int(t) for t in self.s.drafts.tolist()]
        blk = mx.array([[self.anchor, *drafts]])
        res = self.bg._call_backbone_captured(self.m, blk, self.c, n_confirmed=1,
                                              capture_layer_ids=self.d.target_layer_ids)
        mx.eval(res[0], res[3])
        self.anchor = drafts[-1]
        return res[3]

    def predraft(self, captured, seed=None):
        if seed is not None:
            mx.random.seed(seed)
        count = mx.array([2], dtype=mx.int32)
        anchor = mx.array([self.anchor], dtype=mx.int32)
        t0 = time.perf_counter()
        ok = self.d.predraft(GEN_BATCH, self.s, captured, count, anchor)
        t1 = time.perf_counter()
        assert ok
        pre = self.d._predraft
        tokens, accept = pre.proposals[0]
        from omlx.speculative.dflash import selection
        out = list(tokens[:2]) + selection.q_arrays(accept[:2])   # what predraft evaluates
        mx.eval(out)
        t2 = time.perf_counter()
        return t1 - t0, t2 - t0, out

    def adopt(self):
        self.d.adopt_predraft(self.s, 2)
        mx.eval(self.s.drafts)


def apply_stubs(model, drafter, state, stubs):
    import mlx.nn as nn  # noqa: F401
    if "sample" in stubs:
        samp = state.draft_sampler

        def swl(lp, *, rowwise=False):
            scaled = lp * (1.0 / samp.temp)
            tok = mx.random.categorical(scaled)
            return tok, scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
        samp.sample_with_logprobs = swl
    if "markov" in stubs:
        mh = model_dspark(drafter).markov_head
        mh.apply_step_logits = lambda base, prev: base.astype(mx.float32)
    if "head" in stubs:
        dm = model_dspark(drafter)
        V = dm.markov_head._fold_weight.shape[0] if dm.markov_head._fold_weight is not None else 201024
        dm._lm_head_fn = lambda h: mx.broadcast_to(h[..., :1], (*h.shape[:-1], V)) * 1.0


def model_dspark(drafter):
    return drafter.model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="loopmix,moe,preproj,overlap")
    ap.add_argument("--stub", default="")
    ap.add_argument("--draft", default="")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--dump", default="", help="write each cycle's adopted drafts to this file")
    a = ap.parse_args()
    model, drafter, state, cache, bg = setup(a.kernels, a.draft, a.temp)
    apply_stubs(model, drafter, state, set(filter(None, a.stub.split(","))))
    cy = Cycler(model, drafter, state, cache, bg)
    builds, totals, dumped = [], [], []
    for i in range(a.n + 10):
        cap = cy.verify()
        b, t, _ = cy.predraft(cap)
        cy.adopt()
        dumped.append(" ".join(str(int(x)) for x in state.drafts.tolist()))
        if i >= 10:
            builds.append(b)
            totals.append(t)
    if a.dump:
        Path(a.dump).write_text("\n".join(dumped) + "\n")
    print(f"predraft stub={a.stub or '-'} draft={a.draft or '-'}: build {1e3 * st.median(builds):.2f} ms, "
          f"synced {1e3 * st.median(totals):.2f} ms, synced-build {1e3 * (st.median(totals) - st.median(builds)):.2f} ms")


if __name__ == "__main__":
    main()
