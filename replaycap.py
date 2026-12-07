"""Per-cycle replay capture for verifier and draft-sampler studies (INKLING_REPLAY_CAP=dir).

For every stochastic verify whose drafts came from the fused DSpark sampler (draftfuse), records
per draft position j, with p the target's top-p/temperature distribution on row j and q the
production draft distribution actually sampled from:

  r      p(x_j) / q(x_j) for the proposed token (block verification replay)
  a32    sum_v min(p, q) for production q (expected acceptance at this position)
  sib    max_v (p(v) - q(v))+ (oracle bound for one pre-verified sibling of a rejected draft)
  ax32   the same overlap for exact top-32 + top-p (isolates candidate-selection misses)
  a64    ... for top-64 + top-p, and au for the draft's uncapped top-p
  nq     size of the draft's uncapped top-p set
  a16 / at08 / ap09 / ap08   overlap for top-16, temperature x0.8, draft top-p 0.9 / 0.8

  qmax   top-1 probability of production q        } functions of q_j only, i.e. known before
  qent   entropy (nats) of production q           } x_j is drawn: legal inputs to a depth gate
  dmax / dent   the same for the drafter's full-vocabulary distribution (before the top-32 cap)
  as<i>  overlap for a draft restricted to shortlist i (INKLING_REPLAY_SHORTLIST=a.npy,b.npy:
         int token ids; draft log-probs renormalized over the shortlist, then the production
         top-32 + top-p + temperature rule)

plus k, the realized accepted count m and a wall-clock stamp (to join with request times).

INKLING_REPLAY_SFX=1 adds, for suffix-mixing studies (position 1, the second draft): ``req`` and
``hlen`` (the request and its committed history length; each request's history, prompt included,
is written to hist_<pid>_<req>.npy), ``x0`` (the verify's first input token), ``d0`` (the first draft), ``q1ids``/``q1lq``
(the 32 candidates and log-probs the second draft was sampled from) and ``p1ids``/``p1pr`` (the
64 most likely tokens of the target's filtered row-1 distribution and their probabilities).

INKLING_REPLAY_SHORTLIST_CTX=1 also records asc<i>: the overlap for shortlist i united with every
token of the request's history so far (prompt and committed output), the dynamic part of a
drafter shortlist.

INKLING_REPLAY_MASS=1 records nothing per cycle (near full speed): it sums the target's softmax
over every verify row and writes mass_<pid>.npy (float64, (V,)) and the row count, for ranking a
drafter shortlist by target probability mass (tools/make_shortlist.py --mass).

INKLING_REPLAY_HID=6,12,18,... (with depth 3, 4-row verifies) records the target's rows 0-2 part way
through the verify forward, after each listed number of layer visits (48 in all: prelude 0-5, three
loop passes over layers 6-17, coda 42-47), for studying a mid-verify cut of the 4th row:
``h<v>`` the visit output (3, hidden) as float16, and a logit lens through the model's own final
attention-residual mix, norm and head over the blocks completed so far: per row j, ``lr<v>_<j>`` =
p_lens(x_j) / q(x_j) and ``la<v>_<j>`` = sum min(p_lens, q) under the production top-p rule,
``lt<v>_<j>`` / ``le<v>_<j>`` its top-1 probability and entropy, and ``cr<v>_<j>`` / ``ca<v>_<j>`` the
same ratio and overlap with the lens restricted to the draft's own candidates (softmax over q's ids
at the sampler temperature: what an on-GPU cut could afford). Also ``d`` (the three drafts).

Depth: INKLING_REPLAY_KMAX (default 2) positions are recorded. INKLING_REPLAY_DEPTH=N forces a
fixed draft depth N in THIS process only (model settings in ~/.omlx are shared with production
and are not touched): the per-request chain depth and the drafter's block depth both read N.
Side servers only. tools/gate_sim.py needs a capture taken with both set to 3.
Slow (several syncs and two vocab sorts per row); for offline analysis only. Writes chunks
cap_<pid>_<n>.npz every 64 cycles.
"""

from __future__ import annotations

import logging
import os
import time

import mlx.core as mx
import numpy as np

log = logging.getLogger("inkling_kernels")

_DLP: dict = {}        # id(ids array) -> (ids array, draft log-prob row (V,))
_ORDER: list = []
_REC: list = []
_STATE = {"chunk": 0, "pending": None, "state": None}
SFX = os.environ.get("INKLING_REPLAY_SFX") == "1"
CTX = os.environ.get("INKLING_REPLAY_SHORTLIST_CTX") == "1"
MASS = os.environ.get("INKLING_REPLAY_MASS") == "1"
HID = tuple(int(v) for v in os.environ.get("INKLING_REPLAY_HID", "").split(",") if v.strip())
_HS: dict = {"on": False, "visit": 0, "got": {}, "model": None, "hooked": False}
_MASS = {"sum": None, "rows": 0, "n": 0}
_HIST: dict = {}       # request key -> its context-copy history list (prompt + committed tokens)


def _remember(ids, dlp):
    _DLP[id(ids)] = (ids, dlp)
    _ORDER.append(id(ids))
    while len(_ORDER) > 64:
        _DLP.pop(_ORDER.pop(0), None)


def _top_p_probs(lp, top_p, inv_t):
    """Dense distribution of oMLX's apply_top_p rule on a normalized log-prob row (V,)."""
    order = mx.argsort(-lp)
    vals = lp[order]
    probs = mx.exp(vals)
    above = mx.cumsum(probs, inclusive=False)
    keep_sorted = above < top_p
    n = int(keep_sorted.sum().item())
    cut = vals[n - 1]
    kept = lp >= cut                      # ties at the cutoff are kept
    s = mx.where(kept, lp * inv_t, -mx.inf)
    return mx.exp(s - mx.logsumexp(s)), order


def _cand_q(dlp_sorted_vals, order, keep, top_p, inv_t, vocab):
    """Candidate sampler rule on the best `keep` draft tokens: top-p on true probs, temp."""
    v = dlp_sorted_vals[:keep]
    p = mx.exp(v)
    live = mx.cumsum(p, inclusive=False) < top_p
    s = mx.where(live, v * inv_t, -mx.inf)
    q = mx.exp(s - mx.logsumexp(s))
    dense = mx.zeros((vocab,), dtype=mx.float32)
    return dense.at[order[:keep]].add(q)


def _add_mass(combined_lp):
    m = mx.exp(combined_lp.astype(mx.float32).reshape(-1, combined_lp.shape[-1])).sum(axis=0)
    _MASS["sum"] = m if _MASS["sum"] is None else _MASS["sum"] + m
    _MASS["rows"] += int(combined_lp.reshape(-1, combined_lp.shape[-1]).shape[0])
    _MASS["n"] += 1
    mx.async_eval(_MASS["sum"])
    if _MASS["n"] % 256 == 0:
        d = os.environ["INKLING_REPLAY_CAP"]
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, f"mass_{os.getpid()}.npy"), np.array(_MASS["sum"]).astype(np.float64))
        with open(os.path.join(d, f"mass_{os.getpid()}.rows"), "w") as f:
            f.write(str(_MASS["rows"]))


def _write():
    d = os.environ["INKLING_REPLAY_CAP"]
    os.makedirs(d, exist_ok=True)
    keys = _REC[0].keys()
    out = {k: np.array([r[k] for r in _REC]) for k in keys}
    np.savez(os.path.join(d, f"cap_{os.getpid()}_{_STATE['chunk']:05d}.npz"), **out)
    for key, ids in _HIST.items():
        np.save(os.path.join(d, f"hist_{os.getpid()}_{key}.npy"), np.asarray(ids, dtype=np.int32))
    _STATE["chunk"] += 1
    _REC.clear()


def activate() -> None:
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    import draftfuse

    orig_sample = draftfuse._sample

    def sample(sampler, logits, lse):
        tok, ids, logq = orig_sample(sampler, logits, lse)
        _remember(ids, (logits.reshape(-1) - lse.reshape(-1)).astype(mx.float32))
        return tok, ids, logq

    draftfuse._sample = sample

    # drafter shortlist (draftshort.py): the sampler saw compact rows; re-key the remembered row by
    # the vocabulary-id array the drafter hands on, scattered back to the full vocabulary
    import sys as _sys
    ds = _sys.modules.get("draftshort")
    if ds is not None:
        import numpy as _np

        def on_map(cid, vid, cm, vocab):
            ent = _DLP.get(id(cid))
            if ent is None:
                return
            dlp = _np.asarray(ent[1].astype(mx.float32))
            m = _np.asarray(cm.astype(mx.int64))
            full = _np.full(int(vocab), -_np.inf, dtype=_np.float32)
            ok = _np.isfinite(dlp)
            full[m[ok]] = dlp[ok]
            _remember(vid, mx.array(full))

        ds.MAP_HOOK = on_map

    import compat
    orig_verify = compat.verify_caller(bg._verify_stochastic)   # main drops allow_nucleus
    orig_settle = bg._settled_verify

    def verify(sampler, combined_lp, drafts, q, *, allow_nucleus=True):
        if MASS:
            _add_mass(combined_lp)
            return orig_verify(sampler, combined_lp, drafts, q, allow_nucleus=allow_nucleus)
        rec = None
        try:
            rows = list(getattr(q, "_ids", []))
            k = int(drafts.shape[0])
            if rows and len(rows) == k and all(id(r) in _DLP for r in rows):
                rec = _measure(sampler, combined_lp, drafts, q, rows, k)
        except Exception as exc:   # never break decoding
            log.warning("inkling-kernels: replay capture failed: %r", exc)
        _STATE["pending"] = rec
        return orig_verify(sampler, combined_lp, drafts, q, allow_nucleus=allow_nucleus)

    def settle(host, *a, **kw):
        out = orig_settle(host, *a, **kw)
        rec = _STATE["pending"]
        if rec is not None:
            rec["m"] = int(out[0])
            _REC.append(rec)
            _STATE["pending"] = None
            if len(_REC) >= 64:
                _write()
        return out

    bg._verify_stochastic = verify
    bg._settled_verify = settle
    if HID:
        orig_backbone = bg._call_backbone_captured

        def backbone(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
            _hook_layers()
            _HS["got"] = {}
            on = tuple(inputs.shape) == (1, 4)
            if on:
                _HS.update(on=True, visit=0, model=model)
            try:
                return orig_backbone(model, inputs, cache, n_confirmed=n_confirmed,
                                     capture_layer_ids=capture_layer_ids)
            finally:
                _HS["on"] = False

        bg._call_backbone_captured = backbone
    if SFX or CTX:
        orig_cycle = bg._run_verify_cycle_chain

        def cycle(gen_batch, state, **kw):
            _STATE["state"] = state
            try:
                return orig_cycle(gen_batch, state, **kw)
            finally:
                _STATE["state"] = None

        bg._run_verify_cycle_chain = cycle
    if os.environ.get("INKLING_REPLAY_DEPTH"):
        _force_depth(int(os.environ["INKLING_REPLAY_DEPTH"]))
    log.warning("inkling-kernels: replay capture active (%s)", os.environ["INKLING_REPLAY_CAP"])


KMAX = int(os.environ.get("INKLING_REPLAY_KMAX", "2"))
_SHORT: list = []      # dense bool masks (V,), built on first use on the generation thread


def _shortlists(vocab):
    spec = os.environ.get("INKLING_REPLAY_SHORTLIST", "")
    if not spec or _SHORT:
        return _SHORT
    for path in spec.split(","):
        ids = np.load(path).astype(np.int64).reshape(-1)
        mask = np.zeros((vocab,), dtype=bool)
        mask[ids[(ids >= 0) & (ids < vocab)]] = True
        _SHORT.append(mx.array(mask))
    mx.eval(_SHORT)
    log.warning("inkling-kernels: replay capture shortlists: %s", [int(m.sum().item()) for m in _SHORT])
    return _SHORT


def _force_depth(n: int) -> None:
    """Fixed draft depth n for this process, without touching persisted model settings."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    orig_resolve = bg._resolve_mtp_chain_depth
    orig_drafter = bg._drafter_for

    def resolve(model):
        chain, depth, head_clone = orig_resolve(model)
        return chain, (n if chain else depth), head_clone

    def drafter_for(model):
        d = orig_drafter(model)
        if d is not None and getattr(d, "block_size", 0) > n and getattr(d, "depth", n) != n:
            if getattr(d, "adaptive", False):
                raise RuntimeError("INKLING_REPLAY_DEPTH needs a fixed-depth drafter (adaptive is on)")
            log.warning("inkling-kernels: replay capture forces draft depth %d (was %d)", n, d.depth)
            d.depth = n
        return d

    bg._resolve_mtp_chain_depth = resolve
    bg._drafter_for = drafter_for


def _hook_layers() -> None:
    """Observe every layer visit's output (installed at the first verify, after the kernels)."""
    if _HS["hooked"]:
        return
    from omlx.patches.inkling2 import model as M
    prev = M.Inkling2Layer.__call__

    def layer_call(self, h, blocks, cache=None, bank=None, tau=None):
        out = prev(self, h, blocks, cache=cache, bank=bank, tau=tau)
        if _HS["on"]:
            _HS["visit"] += 1
            if _HS["visit"] in HID and out.ndim == 3 and int(out.shape[1]) == 4:
                _HS["got"][_HS["visit"]] = (out[:, :3], [b[:, :3] for b in blocks])
        return out

    M.Inkling2Layer.__call__ = layer_call
    _HS["hooked"] = True


def _owner(model):
    for c in (model, getattr(model, "language_model", None), getattr(model, "_language_model", None)):
        if c is not None and hasattr(c, "lm_head") and hasattr(c, "model"):
            return c
    return model


def _measure_hid(rec, q, dr, k, top_p, inv_t, vocab):
    from omlx.patches.inkling2 import model as M
    got, own = _HS["got"], _owner(_HS["model"])
    rec["d"] = np.array((dr + [-1, -1, -1])[:3], dtype=np.int32)
    if k < 3 or own is None or set(got) != set(HID):
        raise RuntimeError(f"replay capture: mid-verify rows missing (k {k}, visits {sorted(got)})")
    txt = own.model
    for v in HID:
        h3, bl = got[v]
        x = txt.final_input(bl, M._unit_rms(h3.astype(mx.float32)))[:, :, 0]
        xn = M._norm(txt.norm, x).astype(h3.dtype)
        lg = own.logits_from_hidden(xn).astype(mx.float32)[0]          # (3, V)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        rec[f"h{v}"] = np.array(h3[0].astype(mx.float16))
        for j in range(3):
            p, _ = _top_p_probs(lp[j], top_p, inv_t)
            ids = q._ids[j].astype(mx.int32).reshape(-1)
            lq = q._logq[j].astype(mx.float32).reshape(-1)
            qv = mx.exp(lq)
            qd = mx.zeros((vocab,), dtype=mx.float32).at[ids].add(qv)
            x_ = dr[j]
            cl = mx.where(qv > 0, lp[j][ids] * inv_t, -mx.inf)              # lens on the candidates only
            pc = mx.softmax(cl)
            hit = (ids == x_).astype(mx.float32)
            ent = -(p * mx.where(p > 0, mx.log(mx.maximum(p, 1e-30)), 0.0)).sum()
            vals = mx.stack([p[x_] / mx.maximum(qd[x_], 1e-30), mx.minimum(p, qd).sum(), p.max(), ent,
                             (pc * hit).sum() / mx.maximum((qv * hit).sum(), 1e-30),
                             mx.minimum(pc, qv).sum()]).tolist()
            for n, val in zip(("lr", "la", "lt", "le", "cr", "ca"), vals):
                rec[f"{n}{v}_{j}"] = val
    _HS["got"] = {}


def _measure(sampler, combined_lp, drafts, q, rows, k):
    top_p = float(sampler.top_p)
    inv_t = 1.0 / float(sampler.temp)
    vocab = int(combined_lp.shape[-1])
    lp_all = combined_lp.astype(mx.float32)
    dr = drafts.astype(mx.int32).tolist()
    rec = {"t": time.time(), "k": k}
    if SFX:
        st = _STATE["state"]
        cc = getattr(st, "context_copy", None)
        ids = list(getattr(cc, "_ids", []) or [])
        key = id(cc) % 1000003
        _HIST[key] = ids
        rec["req"], rec["hlen"] = key, len(ids)
        rec["x0"] = int(st.next_main.reshape(-1)[0].item()) if st is not None and st.next_main is not None else -1
        rec["d0"] = int(dr[0]) if k > 0 else -1
        n = min(32, int(q._ids[1].reshape(-1).shape[0])) if k > 1 else 0
        qi = np.full(32, -1, dtype=np.int32); ql = np.full(32, -np.inf, dtype=np.float32)
        if n:
            qi[:n] = np.array(q._ids[1].reshape(-1)[:n].astype(mx.int32)); ql[:n] = np.array(q._logq[1].reshape(-1)[:n].astype(mx.float32))
        rec["q1ids"], rec["q1lq"] = qi, ql
        pi = np.full(64, -1, dtype=np.int32); pp = np.zeros(64, dtype=np.float32)
        if k > 1:
            p1, _ = _top_p_probs(lp_all[1], top_p, inv_t)
            o = mx.argsort(-p1)[:64]
            pi[:] = np.array(o.astype(mx.int32)); pp[:] = np.array(p1[o])
        rec["p1ids"], rec["p1pr"] = pi, pp
    shorts = _shortlists(vocab)
    hmask = None
    if CTX and shorts:
        st = _STATE["state"]
        cc = getattr(st, "context_copy", None)
        hids = list(getattr(cc, "_ids", []) or [])
        if hids:
            hmask = mx.zeros((vocab,), dtype=mx.int32).at[mx.array(hids, dtype=mx.int32)].add(1) > 0
    for j in range(KMAX):
        names = ("r", "a32", "sib", "ax32", "a64", "au", "nq", "pq", "a16", "at08", "ap09", "ap08",
                 "qmax", "qent", "dmax", "dent") + tuple(f"as{i}" for i in range(len(shorts)))
        if CTX:
            names += tuple(f"asc{i}" for i in range(len(shorts)))
        if j >= k:
            for n in names:
                rec[f"{n}{j}"] = np.nan
            continue
        p, _ = _top_p_probs(lp_all[j], top_p, inv_t)
        ids = q._ids[j].astype(mx.int32)
        lq = q._logq[j].astype(mx.float32)
        qd = mx.zeros((vocab,), dtype=mx.float32).at[ids].add(mx.exp(lq))
        dlp = _DLP[id(rows[j])][1]
        dorder = mx.argsort(-dlp)
        dvals = dlp[dorder]
        q32 = _cand_q(dvals, dorder, 32, top_p, inv_t, vocab)
        q64 = _cand_q(dvals, dorder, 64, top_p, inv_t, vocab)
        nq = (mx.cumsum(mx.exp(dvals), inclusive=False) < top_p).sum()
        qu = _cand_q(dvals, dorder, 4096, top_p, inv_t, vocab)
        q16 = _cand_q(dvals, dorder, 16, top_p, inv_t, vocab)
        qt8 = _cand_q(dvals, dorder, 32, top_p, inv_t / 0.8, vocab)
        qp9 = _cand_q(dvals, dorder, 32, 0.9, inv_t, vocab)
        qp8 = _cand_q(dvals, dorder, 32, 0.8, inv_t, vocab)
        x = dr[j]
        qv = mx.exp(lq)                                    # production q on its support (padding: 0)
        qent = -(qv * mx.where(qv > 0, lq, 0.0)).sum()
        dprob = mx.exp(dvals)
        dent = -(dprob * mx.where(dprob > 0, dvals, 0.0)).sum()
        extra = [qv.max(), qent, dprob[0], dent]
        for mask in shorts:                                # draft restricted to a shortlist
            ds = mx.where(mask, dlp, -mx.inf)
            ds = ds - mx.logsumexp(ds)
            so = mx.argsort(-ds)
            extra.append(mx.minimum(p, _cand_q(ds[so], so, 32, top_p, inv_t, vocab)).sum())
        for mask in (shorts if CTX else ()):            # ... united with the request's history
            mk = mask if hmask is None else (mask | hmask)
            ds = mx.where(mk, dlp, -mx.inf)
            ds = ds - mx.logsumexp(ds)
            so = mx.argsort(-ds)
            extra.append(mx.minimum(p, _cand_q(ds[so], so, 32, top_p, inv_t, vocab)).sum())
        out = mx.stack([
            p[x] / mx.maximum(qd[x], 1e-30),
            mx.minimum(p, qd).sum(),
            mx.maximum(p - qd, 0.0).max(),
            mx.minimum(p, q32).sum(),
            mx.minimum(p, q64).sum(),
            mx.minimum(p, qu).sum(),
            nq.astype(mx.float32),
            qd[x],
            mx.minimum(p, q16).sum(),
            mx.minimum(p, qt8).sum(),
            mx.minimum(p, qp9).sum(),
            mx.minimum(p, qp8).sum(),
            *extra,
        ]).tolist()
        for n, v in zip(names, out):
            rec[f"{n}{j}"] = v
    if HID:
        _measure_hid(rec, q, dr, k, top_p, inv_t, vocab)
    return rec
