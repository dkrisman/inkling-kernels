"""Opt-in (INKLING_PROBE=1): split oMLX's MTP verify cycle into GPU-synchronized parts.

Wraps the verify forward (_call_backbone_captured) and the drafter (_chain_next_drafts) in
mx.synchronize() pairs, so each part's time includes its GPU work. The syncs remove overlap
between the parts, so the sum is an upper bound on the unprobed cycle. Logs means every 400
verify forwards. Diagnostics only: never enable in the production server.
"""
import logging
import time

log = logging.getLogger("inkling_kernels")


def activate_light() -> None:
    """INKLING_PROBE=2: no extra syncs inside the forward. Per cycle: host build (call ->
    return), GPU wait (return -> logits ready; the generator syncs right after anyway), and
    host time from logits ready to the next verify call (acceptance, rollback, drafting,
    emission)."""
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    import os
    prof_path = os.environ.get("INKLING_PROBE_PROFILE")   # cProfile of the post-sync window
    prof = None
    if prof_path:
        import cProfile
        prof = cProfile.Profile()
    acc = {"build": 0.0, "wait": 0.0, "post": 0.0, "n": 0, "np": 0}
    last = {"ready": None}
    orig_bb = bg._call_backbone_captured

    def bb(*a, **k):
        if prof is not None:
            prof.disable()
        t0 = time.perf_counter()
        if last["ready"] is not None and t0 - last["ready"] < 0.5:
            acc["post"] += t0 - last["ready"]
            acc["np"] += 1
        res = orig_bb(*a, **k)
        t1 = time.perf_counter()
        mx.eval(res[0])
        t2 = time.perf_counter()
        last["ready"] = t2
        if prof is not None:
            if acc["n"] in (1000, 2000, 3000):
                prof.dump_stats(prof_path)
            prof.enable()
        acc["build"] += t1 - t0
        acc["wait"] += t2 - t1
        acc["n"] += 1
        if acc["n"] % 400 == 0:
            n, np_ = acc["n"], max(acc["np"], 1)
            log.warning("inkling-kernels probe2: build %.2f ms, gpu wait %.2f ms, post-sync host %.2f ms per cycle over %d",
                        1e3 * acc["build"] / n, 1e3 * acc["wait"] / n, 1e3 * acc["post"] / np_, n)
        return res

    bg._call_backbone_captured = bb
    log.warning("inkling-kernels: light cycle probe active")


def activate_timeline() -> None:
    """INKLING_PROBE=3: host timeline of a stochastic MTP cycle, no extra syncs.

    sync   = _settled_verify entry (result.tolist() of the verify just returned)
    cycle  = _run_verify_cycle_chain entry/exit, verify = _call_backbone_captured entry/exit.
    Logs per cycle: settle+finish (sync -> cycle exit), outside (cycle exit -> next cycle entry:
    scheduler, detokenize, stream), setup (cycle entry -> verify call), build (verify call),
    pre-sync (verify return -> sync: acceptance graph, predraft build, GPU wait), and sync->sync.
    INKLING_PROBE_DELAY_US adds a busy wait right after the sync (slack test).
    INKLING_PROBE_PROFILE=file profiles the sync -> next verify call window."""
    import os

    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    delay = float(os.environ.get("INKLING_PROBE_DELAY_US", "0")) * 1e-6
    prof_path = os.environ.get("INKLING_PROBE_PROFILE")
    prof = None
    if prof_path:
        import cProfile
        prof = cProfile.Profile()
    keys = ("post", "outside", "setup", "build", "presync", "s2s", "rollback")
    acc = {k: 0.0 for k in keys}
    cnt = {k: 0 for k in keys}
    t = {"sync": None, "cyc_out": None, "cyc_in": None, "bb_out": None, "n": 0}

    def add(k, v):
        if v is not None and 0 <= v < 0.25:
            acc[k] += v
            cnt[k] += 1

    orig_settle = bg._settled_verify

    def settle(*a, **k):
        now = time.perf_counter()
        if t["sync"] is not None:
            add("s2s", now - t["sync"])
        if t["bb_out"] is not None:
            add("presync", now - t["bb_out"])
        t["sync"] = now
        if delay:
            end = now + delay
            while time.perf_counter() < end:
                pass
        if prof is not None:
            prof.enable()
        return orig_settle(*a, **k)

    orig_cycle = bg._run_verify_cycle_chain

    def cycle(*a, **k):
        now = time.perf_counter()
        if t["cyc_out"] is not None:
            add("outside", now - t["cyc_out"])
        t["cyc_in"] = now
        try:
            return orig_cycle(*a, **k)
        finally:
            out = time.perf_counter()
            if t["sync"] is not None:
                add("post", out - t["sync"])
            t["cyc_out"] = out

    orig_bb = bg._call_backbone_captured

    def bb(*a, **k):
        now = time.perf_counter()
        if prof is not None:
            prof.disable()
        if t["cyc_in"] is not None:
            add("setup", now - t["cyc_in"])
        res = orig_bb(*a, **k)
        t["bb_out"] = time.perf_counter()
        add("build", t["bb_out"] - now)
        t["n"] += 1
        if prof is not None and t["n"] in (1500, 3000):
            prof.dump_stats(prof_path)
        if t["n"] % 500 == 0:
            log.warning("inkling-kernels probe3: " + ", ".join(
                f"{k} {1e3 * acc[k] / max(cnt[k], 1):.2f}" for k in keys) + f" ms over {t['n']}")
        return res

    from omlx.patches.inkling2 import model as M

    orig_rb = M.Model.mtp_partial_rollback

    def rb(self, cache, accepted, num_drafts):
        t0 = time.perf_counter()
        try:
            return orig_rb(self, cache, accepted, num_drafts)
        finally:
            # oMLX's batched MTP passes one accepted count per row
            acc = accepted if isinstance(accepted, (list, tuple)) else [accepted]
            if any(int(num_drafts) > int(a) for a in acc):
                add("rollback", time.perf_counter() - t0)

    M.Model.mtp_partial_rollback = rb
    bg._settled_verify = settle
    bg._run_verify_cycle_chain = cycle
    bg._call_backbone_captured = bb
    log.warning("inkling-kernels: timeline probe active (delay %.0f us)", delay * 1e6)


def activate_gc() -> None:
    """INKLING_PROBE_GC=1: log Python GC pauses per generation (count, mean, max) every 200 collections."""
    import gc

    st = {"t": 0.0, "n": [0, 0, 0], "sum": [0.0] * 3, "max": [0.0] * 3, "tot": 0}

    def cb(phase, info):
        if phase == "start":
            st["t"] = time.perf_counter()
            return
        g = info["generation"]
        d = time.perf_counter() - st["t"]
        st["n"][g] += 1
        st["sum"][g] += d
        st["max"][g] = max(st["max"][g], d)
        st["tot"] += 1
        if st["tot"] % 200 == 0:
            log.warning("inkling-kernels gc: " + ", ".join(
                f"gen{i} n={st['n'][i]} mean {1e6 * st['sum'][i] / max(st['n'][i], 1):.0f}us "
                f"max {1e6 * st['max'][i]:.0f}us" for i in range(3)) + f"; thresholds {gc.get_threshold()}")

    gc.callbacks.append(cb)
    log.warning("inkling-kernels: gc probe active")


EVENTS = {1: "sync", 2: "cycle_in", 3: "cycle_out", 4: "verify_in", 5: "verify_out",
          6: "predraft_in", 7: "predraft_out", 8: "chain_in", 9: "chain_out", 10: "rollback_in",
          11: "rollback_out", 12: "async_eval_in", 13: "async_eval_out", 14: "gc_start", 15: "gc_stop",
          16: "eval_in", 17: "eval_out"}


def activate_events() -> None:
    """INKLING_PROBE=4 with INKLING_PROBE_EVENTS=dir: raw host event log (CLOCK_UPTIME_RAW ns, the
    clock Metal System Trace uses) and the calling thread's CPU time, no extra syncs, for aligning host work with a GPU trace.
    Writes ev_<pid>_<n>.npz (codes, ns, plus a wall/uptime clock pair) every 4000 events."""
    import gc
    import os

    import mlx.core as mx
    import numpy as np
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    out_dir = os.environ["INKLING_PROBE_EVENTS"]
    os.makedirs(out_dir, exist_ok=True)
    clk = time.CLOCK_UPTIME_RAW
    now = time.clock_gettime_ns
    cpu = time.thread_time_ns
    buf_c, buf_t, buf_u = [], [], []
    st = {"chunk": 0}

    def ev(code):
        buf_c.append(code)
        buf_t.append(now(clk))
        buf_u.append(cpu())
        if len(buf_c) >= 4000:
            np.savez(os.path.join(out_dir, f"ev_{os.getpid()}_{st['chunk']:04d}.npz"),
                     code=np.array(buf_c, np.int8), t=np.array(buf_t, np.int64),
                     cpu=np.array(buf_u, np.int64),
                     wall=time.time_ns(), up=now(clk))
            st["chunk"] += 1
            buf_c.clear(), buf_t.clear(), buf_u.clear()

    def wrap(obj, name, cin):
        orig = getattr(obj, name)

        def f(*a, **k):
            ev(cin)
            try:
                return orig(*a, **k)
            finally:
                ev(cin + 1)

        setattr(obj, name, f)

    orig_settle = bg._settled_verify

    def settle(*a, **k):
        ev(1)
        return orig_settle(*a, **k)

    bg._settled_verify = settle
    wrap(bg, "_run_verify_cycle_chain", 2)
    wrap(bg, "_call_backbone_captured", 4)
    wrap(bg, "_chain_next_drafts", 8)
    wrap(mx, "async_eval", 12)
    wrap(mx, "eval", 16)
    try:
        from omlx.speculative.dflash import drafter as dfl
        wrap(dfl.DFlashDrafter, "predraft", 6)
    except Exception as exc:
        log.warning("inkling-kernels: predraft events unavailable: %r", exc)
    from omlx.patches.inkling2 import model as M
    wrap(M.Model, "mtp_partial_rollback", 10)
    gc.callbacks.append(lambda phase, info: ev(14 if phase == "start" else 15))
    log.warning("inkling-kernels: event probe active (%s)", out_dir)


def activate_batched() -> None:
    """INKLING_PROBE=5: synced phases of oMLX's batched MTP step with native predraft (nativepre, 0.8.5+), as
    bpredraft's INKLING_PREDRAFT_PROF does for its own step. Per batch size, ms per step: forward (the
    [B, depth + 1] verify), acceptance (to the acceptance graph's result), predraft (the next blocks drafted), settle +
    row cycles (host read, per-request cycle code), rollback, adopt (adopt or redraft, to the step's end), and the gap
    to the next step's forward. Every function is looked up at call time, so the probe sits on nativepre's rebuilt step.
    The syncs remove overlap, so the sum bounds the unprobed step from above. Logged every 200 steps per batch size."""
    import contextlib
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.mlx_lm_mtp import fused_batch as fb
    import conc

    acc = {}
    st = {"b": None, "t": None, "phase": None}

    def mark(name):
        mx.synchronize()
        t = time.perf_counter()
        b = st["b"]
        if b is not None and st["t"] is not None:
            d = acc.setdefault(b, {"steps": 0})
            d[name] = d.get(name, 0.0) + (t - st["t"]) * 1000
        st["t"] = t

    orig_bb = bg._call_backbone_captured

    def backbone(model, inputs, *a, **k):
        batched = conc.BATCHED[0] and getattr(inputs, "ndim", 0) == 2 and inputs.shape[0] > 1
        if not batched:
            return orig_bb(model, inputs, *a, **k)
        if st["phase"] == "adopted":
            mark("gap to next step")
        else:
            mx.synchronize()
        st["b"], st["t"], st["phase"] = int(inputs.shape[0]), time.perf_counter(), "forward"
        out = orig_bb(model, inputs, *a, **k)
        mx.eval([x for x in out[:2] if x is not None])
        mark("forward")
        return out

    bg._call_backbone_captured = backbone
    orig_pre = fb._predraft_rows

    def predraft_rows(*a, **k):
        if st["phase"] != "forward":
            return orig_pre(*a, **k)
        mx.eval(a[3])                       # host_arr: the acceptance packets
        mark("acceptance")
        out = orig_pre(*a, **k)
        mark("predraft")
        st["phase"] = "predrafted"
        return out

    fb._predraft_rows = predraft_rows
    orig_trim = fb._ragged_trim_rows

    @contextlib.contextmanager
    def trim(*a, **k):
        if st["phase"] not in ("forward", "predrafted"):
            with orig_trim(*a, **k) as v:
                yield v
            return
        mark("settle + row cycles")
        with orig_trim(*a, **k) as v:
            yield v
        mark("rollback")
        st["phase"] = "rolled back"

    fb._ragged_trim_rows = trim
    orig_clear = bg._clear_rollback

    def clear(cache):
        out = orig_clear(cache)
        if st["phase"] == "rolled back":
            mark("adopt")
            st["phase"] = "adopted"
            d = acc[st["b"]]
            d["steps"] += 1
            if d["steps"] % 200 == 0:
                n = d["steps"]
                parts = {k: v / n for k, v in d.items() if k != "steps"}
                step = sum(v for k, v in parts.items() if k != "gap to next step")
                log.warning("inkling-kernels: batched step probe: %d requests, %d steps; ms per step (synced): %s; "
                            "step %.1f", st["b"], n, ", ".join(f"{k} {v:.1f}" for k, v in parts.items()), step)
        return out

    bg._clear_rollback = clear
    log.warning("inkling-kernels: batched step probe on (INKLING_PROBE=5, synced phases)")



def activate_join() -> None:
    """INKLING_PROBE=6: a request's way from arrival to its first visible text, in scheduler steps. One log line per
    request: how long it waited for the step in progress, then every step until its first text (ms, how many
    requests were running, whether the step scheduled it, how many of its tokens the step returned). "Text" is the
    scheduler's: any token whose text is not blank, a tag like <think> included, which the API does not show.
    Two "join out" lines per request follow that text on its way out: the engine loop's hand-over to the request's
    stream, the stream reading it, the chunk with visible text leaving oMLX's generator and its HTTP write, with
    the next step's time beside them; and the first outputs' text with the time each was handed over. Every 25
    replies a line counts the first three generated tokens of all replies so far. INKLING_PROBE_SWITCH_US sets the
    interpreter's thread switch interval (a test of whether the event loop waits for the model thread).
    research/kvcore/join_path.py matches these lines with a client's probes."""
    import logging
    import time

    import omlx.scheduler as SCH

    log = logging.getLogger("inkling_kernels")
    add0, step0 = SCH.Scheduler.add_request, SCH.Scheduler.step
    arrived, trail, state = {}, {}, {"busy_since": None}
    heads, headed, head_count = {}, set(), {}
    parts = {}                                  # this step's time inside the admission pieces, ms

    def timed(name):
        orig = getattr(SCH.Scheduler, name, None)
        if orig is None:
            return

        def wrapper(self, *args, **kwargs):
            t = time.perf_counter()
            try:
                return orig(self, *args, **kwargs)
            finally:
                parts[name] = parts.get(name, 0.0) + 1000 * (time.perf_counter() - t)
                parts[name + "#"] = parts.get(name + "#", 0) + 1

        setattr(SCH.Scheduler, name, wrapper)

    for name in ("_schedule_waiting", "_prepare_prefix_cache_for_request", "_do_external_prefill", "_insert_prefilled_request",
                 "_clear_cache", "_advance_chunked_prefills", "_process_batch_responses"):
        timed(name)

    def timed_attr(owner, attr, label):
        orig = getattr(owner, attr, None)
        if orig is None:
            return

        def wrapper(*args, **kwargs):
            t = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                parts[label] = parts.get(label, 0.0) + 1000 * (time.perf_counter() - t)
                parts[label + "#"] = parts.get(label + "#", 0) + 1

        setattr(owner, attr, wrapper)

    def late():
        """Inside mlx-lm's batch step, wrapped at the first step so every patch is in place: the new row's last prompt
        token (split, generate), the batch reconcile before a join, and the join itself (extend and its evaluation)."""
        import sys

        import mlx_lm.generate                      # mlx_lm.generate the attribute is the function: take the module
        G = sys.modules["mlx_lm.generate"]
        timed_attr(G, "_extend_cache", "extend_cache")
        ppb = getattr(G, "PromptProcessingBatch", None)
        if ppb is not None:
            timed_attr(ppb, "split", "prompt_split")
            timed_attr(ppb, "generate", "prompt_generate")
        bgm = sys.modules.get("omlx.patches.mlx_lm_mtp.batch_generator")
        if bgm is not None:
            timed_attr(bgm, "_reconcile_mtp_batch_to_standard", "reconcile")
            timed_attr(bgm, "_prepare_mtp_batch_state_for_next", "prepare_next")
            timed_attr(bgm, "_post_init_mtp", "row_start")
            timed_attr(bgm, "_initial_batch_forward", "start_forward")
            timed_attr(bgm, "_run_verify_cycle_batched", "batch_cycle")

    def add_request(self, request):
        now = time.perf_counter()
        arrived[request.request_id] = (now, state["busy_since"], len(getattr(self, "running", ())),
                                       len(getattr(self, "prefilling", ())))
        return add0(self, request)

    def step(self):
        if not state.get("late"):
            state["late"] = True
            try:
                late()
            except Exception as exc:
                log.warning("inkling-kernels: join probe: the batch step's pieces are not timed: %r", exc)
            try:
                late_server()
            except Exception as exc:
                log.warning("inkling-kernels: join probe: the chunk's making is not timed: %r", exc)
        t0 = time.perf_counter()
        state["busy_since"] = t0
        parts.clear()
        running = len(getattr(self, "running", ()))
        try:
            out = step0(self)
        finally:
            state["busy_since"] = None
        t1 = time.perf_counter()
        got = {o.request_id: o for o in getattr(out, "outputs", ())}
        for o in getattr(out, "outputs", ()):       # every request's first three generated tokens, counted
            ids = heads.get(o.request_id)
            if ids is None:
                if o.request_id in headed:
                    continue
                ids = heads[o.request_id] = []
            ids.extend(int(t) for t in (o.new_token_ids or ()))
            if len(ids) >= 3 or o.finished:
                key = tuple(ids[:3])
                head_count[key] = head_count.get(key, 0) + 1
                del heads[o.request_id]
                headed.add(o.request_id)
                if len(headed) > 20000:
                    headed.clear()
                n = sum(head_count.values())
                if n % 25 == 0:
                    log.warning("inkling-kernels: join probe: first three tokens of %d replies: %s", n,
                                ", ".join(f"{k} x{v}" for k, v in sorted(head_count.items(), key=lambda kv: -kv[1])[:12]))
        sched = set(getattr(out, "scheduled_request_ids", ()) or ())
        for rid in list(arrived):
            at, busy, run0, pre0 = arrived[rid]
            if at > t1:
                continue
            o = got.get(rid)
            steps = trail.setdefault(rid, [])
            steps.append((1000 * (t1 - t0), running, rid in sched, len(o.new_token_ids or ()) if o is not None else 0,
                          bool(o is not None and (o.new_text or "").strip())))
            if rid in sched:
                trail[rid + ":parts"] = "; admission step: " + ", ".join(
                    f"{k.lstrip('_')} {v:.0f} ms" + (f" x{parts[k + '#']}" if parts.get(k + "#", 1) > 1 else "")
                    for k, v in parts.items() if not k.endswith("#"))
            if rid not in sched and o is not None and (o.new_text or "").strip():
                trail[rid + ":parts"] = trail.get(rid + ":parts", "") + "; first-text step: " + ", ".join(
                    f"{k.lstrip('_')} {v:.0f} ms" + (f" x{parts[k + '#']}" if parts.get(k + "#", 1) > 1 else "")
                    for k, v in parts.items() if not k.endswith("#"))
            if (o is not None and (o.new_text or "").strip()) or len(steps) >= 40 or (o is not None and o.finished):
                first = max(0.0, t0 - at) if len(steps) == 1 else None
                wait = 1000 * (trail[rid + ":t0"] - at) if (rid + ":t0") in trail else 1000 * max(0.0, t0 - at)
                log.warning("inkling-kernels: join: %s arrived with %d running, %d in prefill%s; first step began %.0f ms later; "
                            "first text %.0f ms after arrival; steps (ms/running/scheduled/tokens/text): %s",
                            rid[:8], run0, pre0, "" if busy is None else f", {1000 * (at - busy):.0f} ms into a step", wait,
                            1000 * (t1 - at), " ".join(f"{d:.0f}/{r}/{'s' if sc else '-'}/{n}/{'T' if tx else '-'}" for d, r, sc, n, tx in steps)
                            + trail.get(rid + ":parts", ""))
                if o is not None and (o.new_text or "").strip() and len(way) < 64:
                    way[rid] = {"text": t1, "steps": 0, "step_ms": 0.0,
                                "step_outs": [(x.new_text, len(x.new_token_ids or ())) for x in getattr(out, "outputs", ()) if x.request_id == rid]}
                arrived.pop(rid, None)
                trail.pop(rid, None)
                trail.pop(rid + ":t0", None)
                trail.pop(rid + ":parts", None)
            elif len(steps) == 1:
                trail[rid + ":t0"] = t0
        for rid, w in list(way.items()):        # the way out: steps that ran before the first text was handed on
            if w["text"] < t0 and "put" not in w:
                w["steps"] += 1
                w["step_ms"] += 1000 * (t1 - t0)
            elif w["text"] < t0 and "next0" not in w:
                w["next0"], w["next1"] = t0, t1  # the step after the hand-over
            if t1 - w["text"] > 0.5:
                report(rid)
        return out

    # The way out (same probe): from the end of the step that made a request's first text to the engine loop's
    # hand-over (RequestOutputCollector.put, on the event loop's thread), the request's stream reading it, and the
    # HTTP write of that chunk. One "join out" line per request.
    way = {}
    reading, wrote = [], set()

    def report(rid):
        w = way.pop(rid, None)
        if w is None:
            return
        if rid in reading:
            reading.remove(rid)
        ms = lambda a, b: "-" if a not in w or b not in w else f"{1000 * (w[b] - w[a]):.1f}"
        log.warning("inkling-kernels: join out: %s handed to its stream %s ms after the step that made its first text ended "
                    "(%d steps, %.0f ms, ran in between); read %s ms later; write began %s ms later and took %s ms; "
                    "outputs handed over before the write %d, the second %s ms before it; chunk made %s ms after the read; "
                    "the next step began %s ms after the hand-over and took %s ms",
                    rid[:8], ms("text", "put"), w["steps"], w["step_ms"], ms("put", "get"), ms("get", "send0"), ms("send0", "send1"),
                    w.get("puts", 0), ms("put2", "send0"), ms("get", "made"), ms("put", "next0"), ms("next0", "next1"))
        log.warning("inkling-kernels: join out: %s outputs of the first-text step (text, tokens) %r; handed over (ms after the first, text, tokens) %r",
                    rid[:8], w.get("step_outs"), w.get("texts"))

    def late_server():
        """At the first step: oMLX's server module is imported by then."""
        import os
        import re
        import sys

        us = os.environ.get("INKLING_PROBE_SWITCH_US")     # the interpreter's thread switch interval, for a test
        if us:
            sys.setswitchinterval(float(us) * 1e-6)
            log.warning("inkling-kernels: join probe: thread switch interval %s us", us)
        srv = sys.modules.get("omlx.server")
        anext0 = getattr(srv, "_safe_anext", None)
        if anext0 is not None:                              # the chunk as oMLX's stream generator hands it on
            text_s = re.compile(r'"(?:reasoning_)?content":\s*"[^"]')

            async def safe_anext(ait):
                r = await anext0(ait)
                if reading and isinstance(r, str) and text_s.search(r):
                    for rid in reading:
                        w = way.get(rid)
                        if w is not None and "made" not in w:
                            w["made"] = time.perf_counter()
                            break
                return r

            srv._safe_anext = safe_anext

    def way_out():
        from omlx.output_collector import RequestOutputCollector as ROC

        put0, nowait0, get0 = ROC.put, ROC.get_nowait, ROC.get

        def put(self, output):
            w = way.get(getattr(output, "request_id", None))
            if w is not None:
                w.setdefault("put2" if "put" in w else "put", time.perf_counter())
                w["puts"] = w.get("puts", 0) + 1
                if len(w.setdefault("texts", [])) < 6:
                    w["texts"].append((round(1000 * (time.perf_counter() - w["put"]), 1), getattr(output, "new_text", None),
                                       len(getattr(output, "new_token_ids", None) or ())))
            return put0(self, output)

        def seen(output):
            w = way.get(getattr(output, "request_id", None)) if output is not None else None
            if w is not None and "put" in w and "get" not in w:
                w["get"] = time.perf_counter()
                reading.append(output.request_id)
            return output

        def get_nowait(self):
            return seen(nowait0(self))

        async def get(self):
            return seen(await get0(self))

        ROC.put, ROC.get_nowait, ROC.get = put, get_nowait, get
        import importlib
        import re

        # the chunk is written by the response's task, not the one that read the output (oMLX's keep-alive wrapper
        # reads each chunk in a task of its own): a connection's first chunk with text is taken for the request
        # whose first text was read longest ago and not written yet (requests arrive one at a time in the probes)
        text = re.compile(rb'"(?:reasoning_)?content":\s*"[^"]')
        for mod in ("h11_impl", "httptools_impl", "zttp_impl", "zttp_h2_impl"):
            try:
                cyc = importlib.import_module("uvicorn.protocols.http." + mod).RequestResponseCycle
            except Exception:  # noqa: BLE001
                continue

            def wrap(send0):
                async def send(self, message):
                    if (not reading or message.get("type") != "http.response.body" or id(self) in wrote
                            or not text.search(message.get("body") or b"")):
                        return await send0(self, message)
                    if len(wrote) > 4096:
                        wrote.clear()
                    wrote.add(id(self))
                    rid = reading.pop(0)
                    w = way.get(rid)
                    if w is None:
                        return await send0(self, message)
                    w["send0"] = time.perf_counter()
                    try:
                        return await send0(self, message)
                    finally:
                        w["send1"] = time.perf_counter()
                        report(rid)
                return send

            cyc.send = wrap(cyc.send)

    try:
        way_out()
    except Exception as exc:  # noqa: BLE001
        log.warning("inkling-kernels: join probe: the way out is not timed: %r", exc)

    SCH.Scheduler.add_request = add_request
    SCH.Scheduler.step = step
    log.warning("inkling-kernels: join probe on (INKLING_PROBE=6)")


def activate_steps() -> None:
    """INKLING_PROBE=7 with INKLING_PROBE_OUT=file: one JSON line per scheduler step that ran a batch step, for the
    steps around a change of the batch's membership. Per step: its time, the rows before and after, who joined and
    left, each verify forward (rows, block width, ms to its result), the row states at the batched cycle (drafts,
    queued tokens), and the time inside the pieces a join or a leaving row can make slow (cache extend, merge, row
    writes, filter, row start, drafting, rollback). INKLING_PROBE_SYNC=1 also settles the batch cache before the
    cycle ("settle": work a join or a filter left to be evaluated) and waits for each forward, so the parts add up;
    without it the parts are host time only. Diagnostics only: never enable in the production server."""
    import json
    import os
    import sys

    import mlx.core as mx
    import omlx.scheduler as SCH

    import conc

    path = os.environ.get("INKLING_PROBE_OUT")
    sync = os.environ.get("INKLING_PROBE_SYNC") == "1"
    out = open(path, "a", buffering=1) if path else None
    cur = {}                                    # this scheduler step
    last = {"uids": (), "since": 99, "end": None}

    def add(name, ms):
        parts = cur.setdefault("parts", {})
        parts[name] = round(parts.get(name, 0.0) + ms, 2)
        parts[name + "#"] = parts.get(name + "#", 0) + 1

    def timed(owner, attr, label):
        orig = getattr(owner, attr, None)
        if orig is None:
            return

        def wrapper(*args, **kwargs):
            t = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                add(label, 1000 * (time.perf_counter() - t))

        setattr(owner, attr, wrapper)

    # INKLING_PROBE_PROFILE=prefix: cProfile of the batch's filter (a row leaves), of the cache extend (a row joins)
    # and of the first batched cycle after either, written to prefix-NAME.prof every 20 calls
    prof_prefix = os.environ.get("INKLING_PROBE_PROFILE")
    profs, changed = {}, [False]

    def profile(name):
        import contextlib
        import cProfile

        @contextlib.contextmanager
        def run():
            if not prof_prefix or not conc.BATCHED[0]:
                yield
                return
            pr, n = profs.setdefault(name, [cProfile.Profile(), 0])
            pr.enable()
            try:
                yield
            finally:
                pr.disable()
                profs[name][1] = n + 1
                if (n + 1) % 20 == 0:
                    pr.dump_stats(f"{prof_prefix}-{name}.prof")
        return run()

    def profiled(owner, attr, name):
        orig = getattr(owner, attr, None)
        if orig is None:
            return

        def wrapper(*args, **kwargs):
            if name == "filter" and prof_prefix and conc.BATCHED[0] and not profs.get("shapes"):
                profs["shapes"] = True          # once: what the batch cache holds, by layer class
                kinds = {}
                for layer in getattr(args[0], "prompt_cache", None) or ():
                    arrs = conc._arrays(getattr(layer, "cache", None), []) or conc._cache_arrays([layer], [])
                    k = kinds.setdefault(type(layer).__module__ + "." + type(layer).__name__, [0, 0, 0, None])
                    k[0] += 1
                    k[1] += len(arrs)
                    k[2] += sum(int(a.nbytes) for a in arrs)
                    k[3] = [tuple(a.shape) for a in arrs][:7]
                log.warning("inkling-kernels: step probe: the batch cache at a filter: %s", "; ".join(
                    f"{n}: {c} layers, {a} arrays, {b >> 20} MB, e.g. {e}" for n, (c, a, b, e) in kinds.items()))
            with profile(name):
                out = orig(*args, **kwargs)
            changed[0] = True
            return out

        setattr(owner, attr, wrapper)

    def late(bg, _conc):
        from mlx_lm.generate import GenerationBatch as GB
        from omlx.patches.mlx_lm_mtp import fused_batch as fb

        G = sys.modules["mlx_lm.generate"]
        timed(G, "_extend_cache", "extend_cache")
        for attr, label in (("_merge_row_caches", "merge_rows"), ("_replace_cache_rows", "replace_rows"),
                            ("_post_init_mtp", "row_start"), ("_reconcile_mtp_batch_to_standard", "reconcile"),
                            ("_prepare_mtp_batch_state_for_next", "prepare_next"), ("_run_verify_cycle", "row_cycle"),
                            ("_chain_rollback", "chain_rollback"), ("_emit_ragged_responses", "emit")):
            timed(bg, attr, label)
        timed(GB, "filter", "filter")
        timed(GB, "extend", "extend")
        profiled(GB, "filter", "filter")
        profiled(G, "_extend_cache", "extend_cache")
        timed(fb, "_advance_group", "group")
        timed(fb, "_predraft_rows", "predraft")
        try:
            from omlx.speculative.dflash import drafter as DR
            for attr in ("draft", "adopt_predraft_batch", "discard_predraft"):
                timed(DR.DFlashDrafter, attr, "drafter." + attr)
        except Exception:  # noqa: BLE001
            pass
        orig_bb, orig_adv = bg._call_backbone_captured, fb.advance

        def backbone(model, inputs, *a, **k):
            t = time.perf_counter()
            res = orig_bb(model, inputs, *a, **k)
            if sync:
                mx.eval([x for x in res[:2] if x is not None])
            shape = tuple(int(x) for x in getattr(inputs, "shape", ()))
            cur.setdefault("fwd", []).append([*shape, round(1000 * (time.perf_counter() - t), 2)])
            return res

        def advance(batch, batch_state):
            if not conc.BATCHED[0]:
                return orig_adv(batch, batch_state)
            states = [batch_state.states.get(u) for u in batch.uids]
            cur["rows_at_cycle"] = [[int(s.drafts.shape[0]) if getattr(s, "drafts", None) is not None else -1,
                                     len(s.queue), int(bool(s.chain)), int(s.next_main is not None)] if s is not None else None
                                    for s in states]
            t = time.perf_counter()
            if sync:
                mx.eval(conc._cache_arrays(batch.prompt_cache, []))
                mx.synchronize()
                add("settle", 1000 * (time.perf_counter() - t))
            first, changed[0] = changed[0], False
            try:
                if first and prof_prefix:
                    with profile("cycle_after"):
                        return orig_adv(batch, batch_state)
                return orig_adv(batch, batch_state)
            finally:
                if sync:
                    mx.synchronize()
                add("cycle", 1000 * (time.perf_counter() - t))

        bg._call_backbone_captured = backbone
        fb.advance = advance
        log.warning("inkling-kernels: step probe on (INKLING_PROBE=7%s) -> %s", ", synced" if sync else "", path)

    conc.POST_PATCH.append(late)
    step0 = SCH.Scheduler.step

    def uids_of(self):
        gen = getattr(self, "batch_generator", None)
        for name in ("_generation_batch", "_gen_batch", "batch"):
            b = getattr(gen, name, None) if gen is not None else None
            if b is not None and getattr(b, "uids", None) is not None:
                return tuple(b.uids)
        return None

    def step(self):
        cur.clear()
        t0 = time.perf_counter()
        before = uids_of(self)
        try:
            return step0(self)
        finally:
            t1 = time.perf_counter()
            after = uids_of(self)
            if cur and out is not None:
                b, a = set(before or ()), set(after or ())
                changed = b != a
                rec = {"t": round(time.time(), 3), "step_ms": round(1000 * (t1 - t0), 2),
                       "gap_ms": None if last["end"] is None else round(1000 * (t0 - last["end"]), 2),
                       "rows": [len(b), len(a)], "joined": len(a - b), "left": len(b - a), "since": last["since"],
                       "batched": bool(conc.BATCHED[0]), "running": len(getattr(self, "running", ())),
                       "waiting": len(getattr(self, "waiting", ()))}
                rec.update(cur)
                out.write(json.dumps(rec) + "\n")
                last["since"] = 0 if changed else last["since"] + 1
            last["end"] = t1

    SCH.Scheduler.step = step


def activate() -> None:
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    acc = {"verify": 0.0, "verify_build": 0.0, "draft": 0.0, "n": 0, "nd": 0}

    def _arrays(res):
        out = []
        stack = [res]
        while stack:
            r = stack.pop()
            if isinstance(r, mx.array):
                out.append(r)
            elif isinstance(r, (list, tuple)):
                stack.extend(r)
            elif hasattr(r, "__dict__") and not isinstance(r, type):
                stack.extend(v for v in vars(r).values() if isinstance(v, (mx.array, list, tuple)))
        return out

    orig_bb = bg._call_backbone_captured

    def bb(*a, **k):
        mx.synchronize()
        t0 = time.perf_counter()
        res = orig_bb(*a, **k)
        t1 = time.perf_counter()
        mx.eval(_arrays(res))
        mx.synchronize()
        t2 = time.perf_counter()
        acc["verify"] += t2 - t0
        acc["verify_build"] += t1 - t0
        acc["n"] += 1
        if acc["n"] % 400 == 0:
            n, nd = acc["n"], max(acc["nd"], 1)
            log.warning("inkling-kernels probe: verify %.2f ms (graph build %.2f), draft %.2f ms per cycle over %d",
                        1e3 * acc["verify"] / n, 1e3 * acc["verify_build"] / n, 1e3 * acc["draft"] / nd, n)
        return res

    orig_dr = bg._chain_next_drafts

    def dr(gen_batch, state, *a, **k):
        mx.synchronize()
        t0 = time.perf_counter()
        res = orig_dr(gen_batch, state, *a, **k)
        mx.eval([x for x in (getattr(state, "drafts", None), getattr(state, "draft_lps", None)) if isinstance(x, mx.array)])
        mx.synchronize()
        acc["draft"] += time.perf_counter() - t0
        acc["nd"] += 1
        return res

    bg._call_backbone_captured = bb
    bg._chain_next_drafts = dr
    try:   # DFlash/DSpark block drafter: queued before the cycle's host sync
        from omlx.speculative.dflash import drafter as dfl
        orig_pd = dfl.DFlashDrafter.predraft

        def pd(self, *a, **k):
            mx.synchronize()
            t0 = time.perf_counter()
            res = orig_pd(self, *a, **k)
            t1 = time.perf_counter()
            mx.synchronize()
            acc["draft"] += time.perf_counter() - t0
            acc["draft_build"] = acc.get("draft_build", 0.0) + (t1 - t0)
            acc["nd"] += 1
            if acc["nd"] % 400 == 0:
                log.warning("inkling-kernels probe: predraft %.2f ms per cycle (host build %.2f)",
                            1e3 * acc["draft"] / acc["nd"], 1e3 * acc["draft_build"] / acc["nd"])
            return res

        dfl.DFlashDrafter.predraft = pd
    except Exception as exc:
        log.warning("inkling-kernels: predraft probe unavailable: %r", exc)
    log.warning("inkling-kernels: cycle probe active")
