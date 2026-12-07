"""Measurement switches for the cycle head (wave beta, FABLE). No extra GPU syncs.

FABLE_DELAY_US=n with FABLE_DELAY_AT:
  head     busy wait right after the cycle's host sync, on EVERY cycle (the repo's
           INKLING_PROBE_DELAY_US sits in _settled_verify, which the depth gate bypasses on
           narrowed cycles, so it fires on ~1/4 of cycles only);
  presync  busy wait after the predraft is queued, before the sync (control: the host waits there).
FABLE_HEADLOG=1: per-cycle host timeline around the sync, mean over 2000 cycles, to the log:
  tail  = predraft queued -> sync returned (host waiting for the GPU)
  post  = sync returned -> cycle function exit (settle, rollback, adopt predraft)
  out   = cycle exit -> next cycle entry (token emits, scheduler)
  setup = cycle entry -> verify call
  v1    = verify call -> first async_eval returned (first commit)
  head  = sync returned -> first verify commit (the whole exposed stretch)
"""
import logging
import os
import time

log = logging.getLogger("inkling_kernels")
DELAY = float(os.environ.get("FABLE_DELAY_US", "0")) * 1e-6
AT = os.environ.get("FABLE_DELAY_AT", "head")
HEADLOG = bool(os.environ.get("FABLE_HEADLOG"))


def _spin(sec):
    end = time.perf_counter() + sec
    while time.perf_counter() < end:
        pass


def install():
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    st = {"sync": None, "sync0": None, "pd": None, "cyc_out": None, "cyc_in": None, "vin": None, "first": False,
          "n": 0, "rb": 0}
    # medians, not means: the first cycle of a request carries prefill-sized outliers
    acc = {k: [] for k in ("tail", "post", "out", "setup", "v1", "head", "rbms")}

    def add(k, v):
        if v is not None and 0 <= v < 0.25:
            acc[k].append(v)

    def med(k, q=0.5):
        xs = sorted(acc[k])
        return 1e6 * xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")

    def after_sync():
        now = time.perf_counter()
        if st["pd"] is not None:
            add("tail", now - st["pd"])
            st["pd"] = None
        st["sync"] = st["sync0"] = now
        if DELAY and AT == "head":
            _spin(DELAY)

    orig_chain_rb, orig_clear = bg._chain_rollback, bg._clear_rollback

    def chain_rollback(*a, **k):
        after_sync()
        t0 = time.perf_counter()
        try:
            return orig_chain_rb(*a, **k)
        finally:
            add("rbms", time.perf_counter() - t0)

    def clear_rollback(*a, **k):
        after_sync()
        return orig_clear(*a, **k)

    bg._chain_rollback = chain_rollback
    bg._clear_rollback = clear_rollback

    orig_predraft = bg._predraft

    def predraft(*a, **k):
        out = orig_predraft(*a, **k)
        if DELAY and AT == "presync":
            _spin(DELAY)
        st["pd"] = time.perf_counter()
        return out

    bg._predraft = predraft

    if HEADLOG:
        orig_cycle = bg._run_verify_cycle_chain

        def cycle(*a, **k):
            now = time.perf_counter()
            if st["cyc_out"] is not None:
                add("out", now - st["cyc_out"])
            st["cyc_in"] = now
            try:
                return orig_cycle(*a, **k)
            finally:
                out = time.perf_counter()
                if st["sync"] is not None:
                    add("post", out - st["sync"])
                    st["sync"] = None
                st["cyc_out"] = out

        bg._run_verify_cycle_chain = cycle
        orig_bb = bg._call_backbone_captured

        def bb(*a, **k):
            now = time.perf_counter()
            if st["cyc_in"] is not None:
                add("setup", now - st["cyc_in"])
            st["vin"], st["first"] = now, True
            try:
                return orig_bb(*a, **k)
            finally:
                st["first"] = False
                st["n"] += 1
                if st["n"] % 2000 == 0:
                    log.warning("fable headlog (median/p90 us): " + ", ".join(
                        f"{k} {med(k):.0f}/{med(k, 0.9):.0f}" for k in acc)
                        + f" over {st['n']} cycles")
                    for k in acc:
                        acc[k].clear()

        bg._call_backbone_captured = bb
        orig_ae = mx.async_eval

        def async_eval(*a, **k):
            out = orig_ae(*a, **k)
            if st["first"]:
                st["first"] = False
                now = time.perf_counter()
                add("v1", now - st["vin"])
                if st["sync0"] is not None:
                    add("head", now - st["sync0"])      # sync returned -> first verify commit
                    st["sync0"] = None
            return out

        mx.async_eval = async_eval
    # the depth gate's kept counts per request, logged with oMLX's per-request MTP line
    orig_log = bg._log_mtp_stats
    last = {"kept": None}

    def log_mtp_stats(uid, stats, finish_reason):
        try:
            import depthgate as G

            kept = list(G.STATS["kept"])
            prev = last["kept"] or [0] * len(kept)
            d = [a - b for a, b in zip(kept, prev)]
            last["kept"] = kept
            tokens = stats.init_emits + stats.draft_emits + stats.bonus_emits + stats.verify_emits
            log.warning("fable gatemix: kept %d/%d/%d tokens=%d cycles=%d", d[1], d[2], d[3] if len(d) > 3 else 0,
                        tokens, stats.cycles)
        except Exception:  # noqa: BLE001
            pass
        return orig_log(uid, stats, finish_reason)

    bg._log_mtp_stats = log_mtp_stats
    log.warning("fable probe: delay %.0f us at %s, headlog %s", DELAY * 1e6, AT, HEADLOG)
