"""Pinned-seed shadow of the two-stage LM head on live cycles (wave beta, FABLE).

  FABLE_SHADOW=exact,4096,16384     shadow heads: "exact" (the control) and/or M of head2.py
  FABLE_SHADOW_OUT=cycles.jsonl     one JSON record per shadowed cycle (appended)

The live cycle is untouched: it runs the exact head and emits what the exact head's packet says.
In every verify cycle the two-stage head would take (2 to 4 rows, one sampled request whose
target filter is exactly top-p, no logits processors), the cycle's final hidden rows also go
through each shadow head, and the acceptance kernel draws one more packet from the shadow's
log-probabilities with the cycle's own seed (accept._next_seed is a host counter; it is set
back before each shadow draw). After the cycle's sync the packets are compared on the host:

  outcome   the accepted count m and the token the cycle emits after the accepted drafts
            (res[m], or the bonus when every draft is accepted): what the user would see
  packet    every field, including residual draws the cycle does not use
  nucleus   per row, with oMLX's own apply_top_p: whether the kept set changed, the mass of
            the tokens whose membership changed, and whether a kept token carries a logit that
            is not the exact head's
  K-cert    head2.py's certificate evaluated on the shadow's packet: a cycle in which the shadow's
            own top-p keeps a token off the exact logit must fail it ("missed" counts the others)

"exact" evaluates the exact head a second time and draws with the same seed: any difference
there is the comparison's own floor (kernel nondeterminism), not the two-stage head.
Nothing the shadow computes feeds the cycle. Needs head2.py in the kernel tree (FABLE_REPO);
INKLING_HEAD2 must be unset, so that the live head is the exact one.
"""
import collections
import json
import logging
import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
VARIANTS = [v for v in os.environ.get("FABLE_SHADOW", "").split(",") if v]
OUT = os.environ.get("FABLE_SHADOW_OUT", "")
_SH = {"gen": None, "ok": None, "alts": None, "pending": None, "req": 0, "fh": None}
TOT = collections.Counter()
REQ = collections.Counter()


def _outcome(pkt):
    """(accepted drafts, the token emitted after them) of a packet [m, d(k), res(k), bonus, exact]."""
    k = (len(pkt) - 3) // 2
    m = int(pkt[0])
    return m, int(pkt[1 + k + m] if m < k else pkt[1 + 2 * k])


def _write(rec):
    if not OUT:
        return
    if _SH["fh"] is None:
        _SH["fh"] = open(OUT, "a")
    _SH["fh"].write(json.dumps(rec) + "\n")


def install() -> None:
    import accept as A
    import head2 as H2
    from omlx.patches.inkling2 import model as M
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.utils.sampling import apply_top_p

    if int(os.environ.get("INKLING_HEAD2", "0") or 0) > 0:
        raise RuntimeError("FABLE_SHADOW needs the exact head live: unset INKLING_HEAD2")
    ninf = -float("inf")

    # 1. the head: the live (exact) logits, and each shadow head on the same hidden rows
    orig_head = M.Model.logits_from_hidden

    def logits_from_hidden(self, h):
        out = orig_head(self, h)
        gen = _SH["gen"]
        if gen is None or h.ndim < 2 or h.shape[-2] not in H2.ROWS_OK:
            return out
        if _SH["ok"] is None:                             # once per verify cycle
            _SH["ok"] = bool(H2._eligible(bg, gen, int(self.lm_head.weight.shape[0]))
                             and H2.supported(self.lm_head, h))
        if not _SH["ok"]:
            return out
        alts = {}
        for v in VARIANTS:
            if v == "exact":
                alts[v] = (orig_head(self, h), None)
            else:
                y, _, thr = H2.two_stage(self, h, int(v), parts=True)
                alts[v] = (M._logit_tail_compiled(y, self._softcap, self._vocab_bias), thr)
        _SH["alts"] = (out, alts, float(self._softcap))
        return out

    M.Model.logits_from_hidden = logits_from_hidden

    # 2. the acceptance kernel: one more packet per shadow, same seed
    orig_vp = A.verify_packet

    def verify_packet(lp, drafts, qids, qlogq, top_p, temp, debug=False):
        rec, _SH["alts"] = _SH["alts"], None
        n0 = A._SEED["n"]
        pkt = orig_vp(lp, drafts, qids, qlogq, top_p, temp, debug)
        if rec is None or debug:
            return pkt
        live, alts, cap = rec
        rows = int(lp.shape[0])
        if int(live.shape[-2]) != rows:                   # not the forward this packet belongs to
            TOT["shape_skip"] += 1
            return pkt
        z = live.reshape(rows, -1)
        kept = apply_top_p(lp, float(top_p)) > ninf
        shadows = {}
        for name, (alt, thr) in alts.items():
            za = alt.reshape(rows, -1)
            lpa = za - mx.logsumexp(za, axis=-1, keepdims=True)   # as the cycle normalizes its rows
            n1, A._SEED["n"] = A._SEED["n"], n0
            try:
                pa, cuts_a, _, _, _ = orig_vp(lpa, drafts, qids, qlogq, top_p, temp, True)
            finally:
                A._SEED["n"] = n1
            kept_a = apply_top_p(lpa, float(top_p)) > ninf
            diff = kept != kept_a
            # K-cert as head2.py would apply it to this packet (bit 1 of why: the certificate holds)
            why = H2.certify(pa, cuts_a, thr, alt, lpa, cap)[1] if thr is not None else mx.array([3], dtype=mx.int32)
            shadows[name] = (pa, diff.any(axis=-1),
                             mx.where(diff, mx.exp(mx.maximum(lp, lpa)), 0.0).sum(axis=-1),
                             (kept & (za != z)).any(axis=-1),
                             (za != z).sum(),               # sanity: logits that differ at all (0 for the control)
                             (kept_a & (za != z)).any(axis=-1),   # the shadow's own kept set: a token off the exact logit
                             why)
        _SH["pending"] = (pkt, shadows, rows)
        return pkt

    A.verify_packet = verify_packet

    # 3. after the cycle's sync: pull the shadows and compare
    orig_settle = bg._settled_verify

    def settled(host, *a, **k):
        out = orig_settle(host, *a, **k)
        pend, _SH["pending"] = _SH["pending"], None
        if pend is None:
            return out
        pkt, shadows, rows = pend
        mx.eval(pkt, *[x for s in shadows.values() for x in s])
        live = pkt.tolist()
        rec = {"pid": os.getpid(), "req": _SH["req"], "rows": rows, "live": live, "sh": {}}
        REQ["cycles"] += 1
        for name, (pa, changed, moved, inexact, ndiff, own, why) in shadows.items():
            p = pa.tolist()
            ch, ix = [int(x) for x in changed.tolist()], [int(x) for x in inexact.tolist()]
            ow, w = [int(x) for x in own.tolist()], int(why.item())
            rec["sh"][name] = {"pkt": p, "changed": ch, "moved": [float(x) for x in moved.tolist()], "inexact": ix,
                               "ndiff": int(ndiff.item()), "own": ow, "why": w}
            REQ[name + ":ndiff"] += rec["sh"][name]["ndiff"]
            REQ[name + ":flagged"] += not w & 2
            REQ[name + ":missed"] += bool(any(ow) and w & 2)   # a kept token off the exact logit, certificate held
            dense = not (live[-1] and p[-1])               # a kernel overflow in either: redrawn densely
            REQ[name + ":dense"] += dense
            REQ[name + ":outcome"] += (not dense) and _outcome(live) != _outcome(p)
            REQ[name + ":packet"] += (not dense) and live != p
            REQ[name + ":changed_rows"] += sum(ch)
            REQ[name + ":inexact_rows"] += sum(ix)
        REQ["rows"] += rows
        _write(rec)
        return out

    bg._settled_verify = settled

    # 4. which forward is a verify cycle's, and one summary line per request
    orig_cycle = bg._run_verify_cycle_chain

    def cycle(gen_batch, state, **kw):
        _SH["gen"], _SH["ok"], _SH["alts"], _SH["pending"] = gen_batch, None, None, None
        try:
            return orig_cycle(gen_batch, state, **kw)
        finally:
            _SH["gen"] = None

    bg._run_verify_cycle_chain = cycle

    orig_log = bg._log_mtp_stats

    def log_stats(*a, **k):
        parts = [f"{v}: outcome differs {REQ[v + ':outcome']}, packet differs {REQ[v + ':packet']}, "
                 f"nucleus changed in {REQ[v + ':changed_rows']} rows, inexact kept token in {REQ[v + ':inexact_rows']}, "
                 f"dense {REQ[v + ':dense']}, logits that differ per row {REQ[v + ':ndiff'] / max(REQ['rows'], 1):.0f}, "
                 f"certificate failed in {REQ[v + ':flagged']} cycles, missed {REQ[v + ':missed']}" for v in VARIANTS]
        log.warning("fable shadow: request %d, %d cycles, %d rows | %s", _SH["req"], REQ["cycles"], REQ["rows"],
                    " | ".join(parts))
        TOT.update(REQ)
        REQ.clear()
        _SH["req"] += 1
        if _SH["fh"] is not None:
            _SH["fh"].flush()
        return orig_log(*a, **k)

    bg._log_mtp_stats = log_stats
    log.warning("fable shadow: active (%s); the live head is the exact one%s", ",".join(VARIANTS),
                f"; records to {OUT}" if OUT else "")
