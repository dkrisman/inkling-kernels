"""Per-cycle draft-depth gate (opt-in: INKLING_GATE=1 narrow-only, INKLING_GATE=full).

At fixed depth 2 every cycle verifies a 3-row block [next_main, d1, d2]. Extra rows pay only when
the drafts they verify are likely to survive, and the drafter's own confidence says when that is.
The gate keeps j drafts of a block from the entropies H_i of the draft distributions:
  - narrow-only (INKLING_GATE=1, K = 2): the block starts 3 rows wide; d2 is kept iff
    H0 + H1 <= HMAX (default 2.2 nats).
  - full (INKLING_GATE=full, K = 3): the drafter produces a third draft every cycle (~0.1 ms), the
    block starts 4 rows wide; d2 is kept iff H0 + H1 <= HMAX (default 2.8), d3 iff also
    H0 + H1 + H2 <= H3MAX (default 1.7). The thresholds come from the depth-3 replay capture
    (tools/gate_sim.py; ~1/3 of cycles keep 1 draft, ~1/5 keep 3).
A cycle that keeps j < K drafts verifies only those: the token after them is drawn from the
target's row j, exactly as in a depth-j cycle.

Exactness. The decision for position i reads the draft distributions q_1..q_i (each conditioned on
the drafts drawn before it) and nothing about the target or about the drawn token's own
probability, so the depth is chosen from the prefix: token-wise and block verification stay
distribution-exact (tools/check_variable_depth.py enumerates this; a gate reading q_i(d_i) would
not be exact, and none is offered).

Why mid-forward. The entropies exist only once the drafter has run, and the host must not wait for
the drafter before it submits the first verify visits (a drained GPU queue costs ~0.3 ms).
So the block starts K + 1 rows wide; after visit GATE_VISIT (default 2, the last early submit) the
host reads the scores, which were scheduled with the draft itself, while the GPU works on the
visits already queued, and drops the rows past the kept drafts for the remaining visits. Nothing
else in the forward carries rows at that point except layer 0's attention-residual block (the
first tap is visit 5, the loop prelude visit 6).

oMLX's cycle believes it verifies K drafts, so a narrowed forward is presented in that shape:
  - logits, hidden and the drafter taps are padded to K + 1 rows with copies of the last row that
    are never read (acceptance reports m <= j, so only rows 0..m commit);
  - the stochastic verify runs with j drafts on rows 0..j and its packet
    [m, d_1..d_j, res_0..res_{j-1}, bonus, exact] is re-laid as the K-draft packet
    [m, d_1..d_K, res_0..res_{j-1}, bonus, .., bonus, bonus, exact]: with m <= j the cycle emits
    res[m], the residual draw at row m < j or the plain target draw at row j;
  - before the cache rollback the first GATE_VISIT visits (which appended K + 1 rows) drop the
    extra key/value rows and re-cut their conv windows, then the rollback runs as a j-draft verify.
In full mode the drafter's proposal count is 3 while the row's depth stays 2: oMLX clips every
cycle the gate does not take (copy cycles, greedy decoding, logits processors, batched or shared
verifies, adaptive depth) to its usual two drafts, and a gated cycle raises the row's depth to 3
only until its verify forward starts. Greedy and logits-processor requests stop drafting the
third position after their first cycle.

Knobs: INKLING_GATE_HMAX, INKLING_GATE_H3MAX (nats), INKLING_GATE_VISIT (1..5),
INKLING_GATE_FORCE=1|2|3 (drafts kept; also narrow = 1, wide = K; tests). oMLX's per-request MTP
log counts a dropped draft as rejected; this module logs its own counts every 2000 gated cycles.
"""

from __future__ import annotations

import logging
import os
import threading

import mlx.core as mx

from tlmap import TLMap

log = logging.getLogger("inkling_kernels")

MODE = os.environ.get("INKLING_GATE", "")
K = 3 if MODE == "full" else 2                         # drafts a gated block starts with
SCORE_MODE = os.environ.get("INKLING_GATE_SCORE", "ent")   # ent | lpq (0.5 * -log q_i(d_i) + 0.5 * H(q_i) on prefix) | lin
# lin (tools/gate_fit.py prints the line): keep d2 iff a . (H0, H1, NL0) <= t2, d3 iff also
# b . (H0, H1, H2, NL0, NL1) <= t3, NL_i = -log q_i(d_i). Format "a0,a1,a2,t2;b0,b1,b2,b3,b4,t3".
_LIN = os.environ.get("INKLING_GATE_LIN", "")
LIN = None
if SCORE_MODE == "lin":
    try:
        _a, _b = (tuple(float(x) for x in part.split(",")) for part in _LIN.split(";"))
        assert len(_a) == 4 and len(_b) == 6
        LIN = (_a, _b)
    except Exception:  # noqa: BLE001
        raise ValueError("INKLING_GATE_SCORE=lin needs INKLING_GATE_LIN='a0,a1,a2,t2;b0,b1,b2,b3,b4,t3'")
NOPAD_LOGITS = os.environ.get("INKLING_GATE_NOPAD_LOGITS", "0") == "1"
_DEF_HMAX = ("2.6" if SCORE_MODE == "lpq" else "2.8") if K == 3 else ("2.05" if SCORE_MODE == "lpq" else "2.2")
_DEF_H3MAX = "1.6" if SCORE_MODE == "lpq" else "1.7"
HMAX = float(os.environ.get("INKLING_GATE_HMAX", _DEF_HMAX))
H3MAX = float(os.environ.get("INKLING_GATE_H3MAX", _DEF_H3MAX))
GATE_VISIT = max(1, min(5, int(os.environ.get("INKLING_GATE_VISIT", "2"))))
_F = os.environ.get("INKLING_GATE_FORCE", "")
FORCE = {"narrow": 1, "wide": K}.get(_F, int(_F) if _F.isdigit() else 0)
FORCE = min(FORCE, K)
STATS = {"armed": 0, "kept": [0, 0, 0, 0], "acc": [0, 0, 0, 0], "miss": 0, "hsum": 0.0, "repaired": 0}

_SCORES: dict = {}     # id(q._logq[K-1]) -> [logq array (kept alive), score vector, scheduled]
_ORDER: list = []
_T = threading.local()  # _T.cyc: context of the verify cycle in progress on this thread (None outside one)
_PENDING = TLMap()      # per thread: a narrowed verify awaiting its cache rollback: {"wide", "drop", "cache"}
_STATE = {"on": False, "layer": None}


def entropies(logqs):
    """H(q_i) in nats per position for sparse draft log-probabilities (padding is -inf)."""
    lq = mx.stack(list(logqs)).astype(mx.float32)
    p = mx.exp(lq)
    return -(p * mx.where(p > 0, lq, 0.0)).sum(axis=-1)


def prefix_scores(q):
    """[H_0..H_{K-1}, -log q_0(d_0)..-log q_{K-1}(d_{K-1})] when drawn tokens are attached, else H."""
    ent = entropies(q._logq[:K])
    toks = getattr(q, "_tokens", None)
    if SCORE_MODE not in ("lpq", "lin") or not isinstance(toks, list) or len(toks) < K:
        return ent
    ids = mx.stack(q._ids[:K]).astype(mx.int32)
    lq = mx.stack(q._logq[:K]).astype(mx.float32)
    tok = mx.stack([t.reshape(-1)[0].astype(mx.int32) for t in toks[:K]])[:, None]
    live = mx.isfinite(lq) & (ids == tok)
    nlpq = -mx.sum(mx.where(live, lq, 0.0), axis=-1)
    return mx.concatenate([ent, nlpq], axis=0)


def kept_drafts(h) -> int:
    """Drafts to verify from [H0..H_{K-1}] (or + [-log q_0(d_0)..] in lpq prefix-surprise mode).
    In lpq mode, deciding j >= 2 reads only (H0, H1, -log q_0(d_0)); deciding j >= 3 reads only
    (H0, H1, H2, -log q_0(d_0), -log q_1(d_1)), keeping every decision strictly prefix-measurable.
    """
    if FORCE:
        return FORCE
    if len(h) >= 2 * K and LIN is not None and K == 3:
        (a0, a1, a2, t2), (b0, b1, b2, b3, b4, t3) = LIN
        if a0 * h[0] + a1 * h[1] + a2 * h[K] > t2:          # reads H0, H1, -log q_0(d_0)
            return 1
        if b0 * h[0] + b1 * h[1] + b2 * h[2] + b3 * h[K] + b4 * h[K + 1] > t3:   # + H2, -log q_1(d_1)
            return 2
        return 3
    if len(h) >= 2 * K and SCORE_MODE == "lpq":
        u0 = 0.5 * h[K] + 0.5 * h[0]
        if u0 + h[1] > HMAX:
            return 1
        if K < 3:
            return 2
        u1 = 0.5 * h[K + 1] + 0.5 * h[1]
        if u0 + u1 + h[2] > H3MAX:
            return 2
        return 3
    s2 = h[0] + h[1]
    if s2 > HMAX:
        return 1
    if K < 3 or s2 + h[2] > H3MAX:
        return 2
    return 3


def _score_entry(q):
    key = id(q._logq[K - 1])
    entry = _SCORES.get(key)
    if entry is None or entry[0] is not q._logq[K - 1]:
        entry = [q._logq[K - 1], prefix_scores(q), False]
        _SCORES[key] = entry
        _ORDER.append(key)
        while len(_ORDER) > 16:
            _SCORES.pop(_ORDER.pop(0), None)
    return entry


def _gateable_q(q) -> bool:
    lq = getattr(q, "_logq", None)
    return isinstance(lq, list) and len(lq) == K and len(getattr(q, "_ids", ())) == K


def relay_packet(packet, drafts, j):
    """j-draft packet [m, d_1..d_j, res_0..res_{j-1}, bonus, exact] -> the K-draft layout (m <= j)."""
    d = drafts.astype(mx.int32).reshape(-1)
    bonus = packet[1 + 2 * j:2 + 2 * j]
    return mx.concatenate([packet[0:1], d, packet[1 + j:1 + 2 * j], *([bonus] * (K - j)), bonus,
                           packet[2 + 2 * j:3 + 2 * j]])


def relay_host(vals, drafts_host, j):
    """Host j-draft tokens [m, d_1..d_j, res_0..res_{j-1}, bonus] -> the K-draft layout."""
    bonus = vals[1 + 2 * j]
    return [vals[0], *drafts_host[:K], *vals[1 + j:1 + 2 * j], *([bonus] * (K - j)), bonus]


def pad_rows(a, n):
    """Append n copies of the last row along axis 1 (never read: only rows 0..m <= j commit)."""
    if a is None or n <= 0:
        return a
    return mx.concatenate([a] + [a[:, -1:]] * n, axis=1)


_TRIM_PER_ROW = False
try:
    import inspect as _inspect

    from omlx.patches.inkling2 import cache as _windows
    _TRIM_PER_ROW = "counts" in _inspect.signature(_windows.trim).parameters
except Exception:  # noqa: BLE001
    pass


def unwiden(visit_caches, wide: int, width: int, windows, drop: int = 1) -> None:
    """Make the first ``wide`` visits of a narrowed verify look like a verify ``drop`` rows
    narrower: drop the extra key/value rows and stashed conv-window rows, re-cut the states."""
    for kv, conv in visit_caches[:wide]:
        padded = getattr(conv, "_omlx_verify_xp", None)
        if padded is None:
            raise RuntimeError("depth gate: a wide visit has no verify windows to re-cut")
        if kv is None:
            # oMLX 0.8.4+'s windows.trim takes one count per row (batch rollback); 0.8.3's one count
            if not windows.trim(conv, [drop] if _TRIM_PER_ROW else drop):
                raise RuntimeError("depth gate: could not trim a wide visit's window")
        elif kv.trim(drop) != drop:
            raise RuntimeError("depth gate: could not trim a wide visit's keys")
        base = windows.CONV if kv is None else 0
        for slot, xp in list(padded.items()):
            cut = xp[:, :-drop]
            padded[slot] = cut
            conv[base + slot] = cut[:, -width:]


def _arm(bg, gen_batch, state, kw):
    """Context for a cycle the gate may narrow, else None."""
    if any(v is not None and v is not False and v != 0.0 for v in kw.values()):
        return None                                   # shared / deferred / precomputed verifies
    drafts, q = getattr(state, "drafts", None), getattr(state, "draft_accept_lps", None)
    if drafts is None or int(drafts.shape[0]) != K or getattr(state, "copy_drafts", False):
        return None
    if getattr(state, "controller", None) is not None or not _gateable_q(q):
        return None
    if int(getattr(state, "depth", 0) or 0) != 2:
        return None
    if len(getattr(gen_batch, "uids", ())) != 1 or bg._is_greedy(gen_batch):
        return None
    if bg._proc_list(gen_batch) is not None or bg._cluster_mtp(gen_batch.model) is not None:
        return None
    if bg._drafter_for(gen_batch.model) is None:
        return None
    entry = _score_entry(q)
    if not entry[2] and not FORCE:                    # a draft that was not predrafted: schedule now
        mx.async_eval(entry[1])
        entry[2] = True
    return {"score": entry[1], "active": False, "used": False, "visit": 0, "j": K,
            "h": None, "m": None, "cache": gen_batch.prompt_cache, "state": state, "depth": None}


def _log_stats() -> None:
    a = STATS["armed"]
    if a and a % 2000 == 0:
        kept, acc = STATS["kept"], STATS["acc"]
        log.warning("inkling-kernels: depth gate (%s) kept 1/2/3 drafts in %s of %d cycles, mean H0+H1 %.2f; "
                    "drafts accepted per cycle by depth %s; dense redraws %d",
                    MODE, "/".join(str(x) for x in kept[1:K + 1]), a, STATS["hsum"] / a,
                    "/".join(f"{acc[i] / max(kept[i], 1):.3f}" for i in range(1, K + 1)), STATS["miss"])


def _install_layer_hook() -> None:
    """Wrap Inkling2Layer.__call__ outermost (after every kernel module has installed itself)."""
    from omlx.patches.inkling2 import model as M

    if M.Inkling2Layer.__call__ is _STATE["layer"]:
        return
    prev = M.Inkling2Layer.__call__

    def layer_call(self, h, blocks, cache=None, bank=None, tau=None):
        out = prev(self, h, blocks, cache=cache, bank=bank, tau=tau)
        c = getattr(_T, "cyc", None)
        if c is None or not c["active"]:
            return out
        c["visit"] += 1
        if c["visit"] != GATE_VISIT:
            return out
        c["active"] = False                           # one decision per verify forward
        if out.ndim != 3 or int(out.shape[0]) != 1 or int(out.shape[1]) != K + 1:
            return out
        if FORCE:
            j = FORCE
        else:
            hv = c["score"].tolist()                  # waits for the drafter only; visits are queued
            c["h"] = hv[0] + hv[1]
            j = kept_drafts(hv)
        c["j"] = j
        if j < K:
            _PENDING.update(wide=GATE_VISIT, drop=K - j, cache=c["cache"])
            out = out[:, :j + 1]
            for i in range(len(blocks)):              # blocks completed so far (layer 0's)
                blocks[i] = blocks[i][:, :j + 1]
        return out

    M.Inkling2Layer.__call__ = layer_call
    _STATE["layer"] = layer_call


def activate() -> None:
    """Install the gate. Call after the acceptance kernels (accept.py) are active."""
    from omlx.patches.inkling2 import cache as windows
    from omlx.patches.inkling2 import model as M
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.speculative.dflash import drafter as DR
    from omlx.speculative.dflash import selection as SEL

    if _STATE["on"] or MODE not in ("1", "full"):
        return
    _STATE["on"] = True

    # 0. full mode: the drafter proposes K positions; the row's depth (and so oMLX's clip) stays 2
    if K > 2:
        orig_count = DR.DFlashDrafter._proposal_count

        def proposal_count(self, state):
            n = orig_count(self, state)
            if getattr(state, "controller", None) is not None or n != 2 or getattr(state, "_ik_nogate", False):
                return n
            return min(K, self.block_size - 1)

        DR.DFlashDrafter._proposal_count = proposal_count

    # 1. the scores are scheduled with the draft's own q arrays (no extra command buffer)
    orig_q_arrays = SEL.q_arrays

    def q_arrays(accept_lps):
        out = orig_q_arrays(accept_lps)
        if _gateable_q(accept_lps):
            entry = _score_entry(accept_lps)
            entry[2] = True
            out = [*out, entry[1]]
        return out

    SEL.q_arrays = q_arrays

    # 2. one context per verify cycle
    orig_cycle = bg._run_verify_cycle_chain

    def cycle(gen_batch, state, **kw):
        if _PENDING:                                  # cannot happen unless a cycle died mid-way
            log.warning("inkling-kernels: depth gate found an unfinished narrowed verify; dropped")
            _PENDING.clear()
        if K > 2 and not hasattr(state, "_ik_nogate"):   # requests the gate never takes: no third draft
            try:
                state._ik_nogate = bool(bg._is_greedy(gen_batch) or bg._proc_list(gen_batch) is not None)
            except Exception:  # noqa: BLE001
                state._ik_nogate = False
        c = _T.cyc = _arm(bg, gen_batch, state, kw)
        if c is not None:
            _install_layer_hook()
            if K > 2:                                 # keep all K drafts through oMLX's clip
                c["depth"] = state.depth
                state.depth = K
        try:
            return orig_cycle(gen_batch, state, **kw)
        except BaseException:
            if _PENDING:                              # leave the caches as a clean narrower verify
                try:
                    pend = dict(_PENDING)
                    _PENDING.clear()
                    model = _text_model_owner(gen_batch.model)
                    unwiden(model.model.visit_caches(pend["cache"]), pend["wide"],
                            model.args.text.sconv_kernel_size - 1, windows, pend["drop"])
                    STATS["repaired"] += 1
                except Exception as exc:  # noqa: BLE001
                    log.warning("inkling-kernels: depth gate could not repair caches: %r", exc)
            raise
        finally:
            _T.cyc = None
            if c is not None:
                if c["depth"] is not None:
                    state.depth = c["depth"]
                if c["used"]:
                    STATS["armed"] += 1
                    STATS["hsum"] += c["h"] or 0.0
                    STATS["kept"][c["j"]] += 1
                    STATS["acc"][c["j"]] += c["m"] or 0
                    _log_stats()

    bg._run_verify_cycle_chain = cycle

    # 3. the verify forward: arm the layer hook, then present a narrowed result as K + 1 rows
    orig_backbone = bg._call_backbone_captured

    def backbone(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
        c = getattr(_T, "cyc", None)
        if c is None or c["used"] or tuple(inputs.shape) != (1, K + 1) or not capture_layer_ids:
            return orig_backbone(model, inputs, cache, n_confirmed=n_confirmed,
                                 capture_layer_ids=capture_layer_ids)
        if c["depth"] is not None:                    # past the clip: copy proposals see depth 2
            c["state"].depth = c["depth"]
            c["depth"] = None
        c["used"], c["visit"], c["active"] = True, 0, True
        try:
            res = orig_backbone(model, inputs, cache, n_confirmed=n_confirmed,
                                capture_layer_ids=capture_layer_ids)
        finally:
            c["active"] = False
        if c["j"] >= K:
            return res
        n = K - c["j"]
        logits, hidden, rollback_state, captured = res
        if captured is not None:
            captured = [pad_rows(x, n) for x in captured]
        out_logits = logits if NOPAD_LOGITS else pad_rows(logits, n)
        return out_logits, pad_rows(hidden, n), rollback_state, captured

    bg._call_backbone_captured = backbone

    # 4. acceptance: j drafts on rows 0..j, re-laid as the K-draft packet
    import compat
    orig_verify = compat.verify_caller(bg._verify_stochastic)   # main drops allow_nucleus
    orig_settle = bg._settled_verify

    def verify(sampler, combined_lp, drafts, draft_accept_lps, *, allow_nucleus=True):
        c = getattr(_T, "cyc", None)
        if c is None or c["j"] >= K or not c["used"]:
            return orig_verify(sampler, combined_lp, drafts, draft_accept_lps, allow_nucleus=allow_nucleus)
        j = c["j"]
        one = orig_verify(sampler, combined_lp[:j + 1], drafts[:j], draft_accept_lps[:j],
                          allow_nucleus=allow_nucleus)
        return relay_packet(one, drafts, j)

    def settle(host, sampler, combined_lp, drafts, draft_accept_lps):
        c = getattr(_T, "cyc", None)
        if c is None or c["j"] >= K or not c["used"]:
            out = orig_settle(host, sampler, combined_lp, drafts, draft_accept_lps)
            if c is not None:
                c["m"] = int(out[0])
            return out
        j = c["j"]
        *packet, exact = host
        if exact:
            out = list(packet)
        else:                                         # kernel overflow: dense redraw, j drafts
            STATS["miss"] += 1
            vals = bg._stochastic_verify_tokens(
                sampler, combined_lp[:j + 1], drafts[:j], draft_accept_lps[:j]).tolist()
            out = relay_host(vals, packet[1:1 + K], j)
        if int(out[0]) > j:
            raise RuntimeError("depth gate: a narrowed cycle accepted more drafts than it verified")
        c["m"] = int(out[0])
        return out

    bg._verify_stochastic = verify
    bg._settled_verify = settle

    # 5. cache rollback of a narrowed verify
    orig_rollback = M.Model.mtp_partial_rollback

    def rollback(self, cache, accepted, num_drafts):
        if not _PENDING:
            return orig_rollback(self, cache, accepted, num_drafts)
        pend = dict(_PENDING)
        _PENDING.clear()
        j = K - pend["drop"]
        if int(num_drafts) != K or int(accepted) > j:
            raise RuntimeError("depth gate: unexpected rollback (%r of %r)" % (accepted, num_drafts))
        unwiden(self.model.visit_caches(cache), pend["wide"], self.args.text.sconv_kernel_size - 1,
                windows, pend["drop"])
        return orig_rollback(self, cache, accepted, j)

    M.Model.mtp_partial_rollback = rollback

    # 6. the kept counts per request, next to oMLX's per-request MTP line (tools/ab_adjust.py and
    # tools/ab_analyze.py read it: the cumulative line above covers whole 2,000-cycle blocks only)
    orig_log = getattr(bg, "_log_mtp_stats", None)
    if orig_log is not None:
        last = {"kept": [0] * len(STATS["kept"])}

        def log_mtp_stats(uid, stats, finish_reason):
            try:
                kept = list(STATS["kept"])
                d = [a - b for a, b in zip(kept, last["kept"])]
                last["kept"] = kept
                tokens = stats.init_emits + stats.draft_emits + stats.bonus_emits + stats.verify_emits
                log.warning("inkling-kernels gatemix: kept %d/%d/%d tokens=%d cycles=%d", d[1], d[2],
                            d[3] if len(d) > 3 else 0, tokens, stats.cycles)
            except Exception:  # noqa: BLE001 (logging only)
                pass
            return orig_log(uid, stats, finish_reason)

        bg._log_mtp_stats = log_mtp_stats
    if LIN is not None:
        rule = "linear score %s (H0, H1, -log q0(d0) | + H2, -log q1(d1))" % _LIN
    elif SCORE_MODE == "lpq":
        rule = ("keep d2 iff u0 + H1 <= %.2f, d3 iff u0 + u1 + H2 <= %.2f, u_i = (H_i - log q_i(d_i)) / 2"
                % (HMAX, H3MAX))
    else:
        rule = "keep d2 iff H0 + H1 <= %.2f%s" % (HMAX, f", d3 iff + H2 <= {H3MAX:.2f}" if K > 2 else "")
    log.warning("inkling-kernels: depth gate active (%s: blocks start %d rows wide, %s, decided after visit %d%s)",
                "full" if K > 2 else "narrow-only", K + 1, rule, GATE_VISIT,
                f", forced {FORCE} drafts" if FORCE else "")


def _text_model_owner(model):
    """The Inkling 2 ``Model`` (owner of ``.model`` text model and ``.args``) behind a wrapper."""
    for candidate in (model, getattr(model, "language_model", None), getattr(model, "_language_model", None)):
        if candidate is not None and hasattr(candidate, "mtp_partial_rollback") and hasattr(candidate, "model"):
            return candidate
    return model
