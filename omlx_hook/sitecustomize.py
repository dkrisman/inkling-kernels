"""Loaded at interpreter start when omlx_hook/ is on PYTHONPATH (see examples/omlx-inkling.sh).

INKLING_KERNELS=loopmix enables the custom Inkling 2 kernels from this repository.
Unset it (or drop the PYTHONPATH entry) to run stock oMLX.
"""
import os

if os.environ.get("INKLING_SWITCH_US"):  # GIL switch interval (experiment)
    import sys

    sys.setswitchinterval(float(os.environ["INKLING_SWITCH_US"]) * 1e-6)

if os.environ.get("INKLING_KERNELS"):
    try:
        import inkling_hook

        inkling_hook.activate(os.environ["INKLING_KERNELS"])
    except Exception as exc:  # never break interpreter start-up
        import sys

        print(f"[inkling-kernels] hook disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_PACK_PREFILL", "") not in ("", "0"):   # waiting requests' prefill chunks in one forward (packfill.py); before prefillbuf, whose per-visit evaluation then covers a packed forward
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import packfill

        packfill.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] packed prefill disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_STALL_MS"):   # contended prefill chunks sized by the rate at the request's own context (stallcap.py)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import stallcap

        stallcap.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] stallcap disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_JOIN_FAST", "") not in ("", "0"):   # a chat request joins the step about to start (joinfast.py); before conc
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import joinfast

        joinfast.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] joinfast disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_JOIN_SETTLE", "") not in ("", "0"):   # a join or a leaving row evaluates the batch cache once and keeps the buffer pool (joinsettle.py); it registers with conc
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import joinsettle

        joinsettle.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] joinsettle disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_JOIN_DIRECT", "") not in ("", "0"):   # a request joining the lanes keeps the running requests' state and caches (joindirect.py); it registers with conc
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import joindirect

        joindirect.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] joindirect disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_START_DIRECT", "") not in ("", "0"):   # a request's first block is drafted from its prompt, without the one-token forward (startdirect.py); it registers with conc
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import startdirect

        startdirect.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] startdirect disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_WIN_APART", "") not in ("", "0"):   # parked (0.02 s at four or more running requests): a batch's sliding-window states stay per request until a batched forward reads them (experiments/winapart.py)
    try:
        import sys

        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
        import winapart

        winapart.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] winapart disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_PREFILL_BUF_MB"):   # prefill under MLX's own command-buffer cap (prefillbuf.py); innermost: before the kernels' first forward
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import prefillbuf

        prefillbuf.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] prefill buffer cap disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_PROBE"):
    try:
        import cycle_probe

        {"2": cycle_probe.activate_light, "3": cycle_probe.activate_timeline,
         "4": cycle_probe.activate_events, "5": cycle_probe.activate_batched, "6": cycle_probe.activate_join,
         "7": cycle_probe.activate_steps}.get(
            os.environ["INKLING_PROBE"], cycle_probe.activate)()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] probe disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_PROBE_GC"):
    try:
        import cycle_probe

        cycle_probe.activate_gc()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] gc probe disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_DRAFT_VEC"):   # vectorized ring writes in batched drafts (draftvec.py); before draftw
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import draftvec

        draftvec.install()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] draft ring vectorization disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_DSPARK_WEIGHTS") or os.environ.get("INKLING_DSPARK_LONG_WEIGHTS"):   # another DSpark drafter checkpoint (draftw.py)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import draftw

        if os.environ.get("INKLING_DSPARK_WEIGHTS"):
            draftw.activate()
        if os.environ.get("INKLING_DSPARK_LONG_WEIGHTS"):
            draftw.activate_long()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] drafter weights override disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_STORE_TAIL"):   # a stored conversation ends at the prompt, not inside the reply (storetail.py)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import storetail

        storetail.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] prompt-end store disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_SNAP_EVERY"):   # fewer sliding-window snapshots in the prompt cache (snapthin.py)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import snapthin

        snapthin.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] snapshot thinning disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_LOG_UIDS"):   # research: log each request's uid and prompt length (draftw.log_uids)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import draftw

        draftw.log_uids()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] request uid logging disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_KV_SIM"):   # research: a simulated quantized KV cache (research/kvcore/kvsim.py)
    try:
        import sys

        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "kvcore"))
        import kvsim
        from omlx.patches.inkling2 import model as _ik_M

        _ik_make = _ik_M.Model.make_cache
        _ik_mode = os.environ["INKLING_KV_SIM"]
        _ik_M.Model.make_cache = lambda self: kvsim.wrap(_ik_make(self), _ik_mode)
        print(f"[inkling-kernels] simulated KV quantization: {_ik_mode} (research; outputs are not the model's)", file=sys.stderr)
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] simulated KV quantization disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_DSPARK_CTX"):   # long context for the drafter's global layer (dsparkctx.py, experiment)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import dsparkctx

        dsparkctx.install()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] drafter context override disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_COPY_K"):   # copy-aware draft depth for DSpark cycles (copyk.py)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import copyk

        copyk.activate(int(os.environ["INKLING_COPY_K"]))
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] copy depth disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_DRAFT"):
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _opts = [o for o in os.environ["INKLING_DRAFT"].split(",") if o]
        import draftfuse

        if "fuse" in _opts:   # shorter DSpark draft tail (draftfuse.py)
            draftfuse.activate()
        if "accept" in _opts:   # acceptance kernels (accept.py); falls back to oMLX + nucleus
            import accept

            accept.activate()
        elif "nucleus" in _opts:   # nucleus fast path in stochastic verify (draftfuse.py)
            draftfuse.activate_nucleus()
        _q = [o for o in _opts if o not in ("fuse", "nucleus", "accept")]
        if _q:   # lighter drafter weights (draftq.py)
            import draftq

            draftq.activate(",".join(_q))
        if os.environ.get("INKLING_DRAFT_SHORTLIST"):   # drafter vocabulary shortlist (draftshort.py)
            import draftshort

            draftshort.activate(os.environ["INKLING_DRAFT_SHORTLIST"])
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] draft options disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_REPLAY_CAP"):   # per-cycle verifier/sampler capture (replaycap.py)
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import replaycap

        replaycap.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] replay capture disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_GATE"):   # per-cycle depth gate (depthgate.py); after INKLING_DRAFT's accept
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import depthgate

        depthgate.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] depth gate disabled: {exc!r}", file=sys.stderr)

if int(os.environ.get("INKLING_HEAD2", "0") or 0) > 0:   # two-stage verify LM head (head2.py): NOT exact, experiment
    try:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import head2

        head2.activate()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] two-stage head disabled: {exc!r}", file=sys.stderr)

if os.environ.get("INKLING_CONC"):   # concurrent requests keep MTP: slice | lanes:N (conc.py; wave gamma, not live)
    try:
        import conc

        conc.install(os.environ["INKLING_CONC"])
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] concurrent MTP disabled: {exc!r}", file=sys.stderr)

# the batched-forward pieces without the concurrency module (conc.py installs them itself and is built for
# Mini's single-sequence stack). For models served on oMLX's own batched MTP, e.g. Inkling 2 Small: split-K
# experts (INKLING_EXPERT_SPLITK) and shared-tile batched attention (INKLING_BATCH_KERNELS=attn).
# Only with INKLING_BATCH_ONLY=1 and without INKLING_CONC; off by default.
if os.environ.get("INKLING_BATCH_ONLY") == "1" and not os.environ.get("INKLING_CONC"):
    try:
        import sys

        _repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if _repo not in sys.path:
            sys.path.append(_repo)
        if os.environ.get("INKLING_BATCH_KERNELS"):
            import batchkern

            batchkern.install()
        if os.environ.get("INKLING_EXPERT_SPLITK"):
            import expsplit

            expsplit.install()
    except Exception as exc:
        import sys

        print(f"[inkling-kernels] batched-forward pieces disabled: {exc!r}", file=sys.stderr)
