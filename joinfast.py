"""A chat request joins the scheduler step that is about to start (INKLING_JOIN_FAST=gate,burst,cycle; default off).

A chat request reaches oMLX's scheduler through two hand-offs to the model thread, each queued behind whatever that
thread is running: its prompt is rendered there (`VLMBatchedEngine._process_chat_messages`; vision encoding needs the
thread, and text-only prompts take the same path), then `Scheduler.add_request` puts it in the waiting list. The
engine loop submits the next step as soon as the last one returns, so the second hand-off usually lands behind a
step that started while the request's coroutine had not yet run on from the first: one whole scheduler step of
waiting between the two. oMLX closes that gap after a prefill chunk (a barrier task in the engine loop), not after a
decode step.

This module wraps the engine's executor and does three things, each a word of INKLING_JOIN_FAST:

gate    a step submitted while a rendered request has not been added yet waits on the model thread (at most
        INKLING_JOIN_GATE_MS, default 20, after the render finished) for that request's add_request, runs it there
        itself and then runs the step: the request is admitted one step sooner.
burst   with one request running oMLX chains decode steps for 100 ms per hand-off; a chain ends at the next step
        once a request's prompt is waiting for the thread.
cycle   the lanes run one decode cycle per step instead of INKLING_CONC's two while a request is arriving (its
        prompt is queued or rendered, or it was added less than INKLING_JOIN_HOLD_MS ago, default 300, and has shown
        no text yet): the steps a new request waits for are half as long, the others stay as they are.

Nothing changes in what any request computes: the same calls run on the same thread in the same order, except that
an add_request can run before a step it would have queued behind.

`activate()` is called from omlx_hook/sitecustomize.py when INKLING_JOIN_FAST is set.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
import threading
import time
from collections import deque

log = logging.getLogger("inkling_kernels")
_V = os.environ.get("INKLING_JOIN_FAST", "")
ON = {"gate", "burst", "cycle"} if _V == "1" else {w for w in _V.split(",") if w and w != "0"}
GATE_S = float(os.environ.get("INKLING_JOIN_GATE_MS", "20") or 0) / 1000.0
HOLD_S = float(os.environ.get("INKLING_JOIN_HOLD_MS", "300") or 0) / 1000.0
LOG_EVERY = int(os.environ.get("INKLING_JOIN_LOG", "50") or 0)
GATES: list = []                    # every engine's gate (one per loaded model)
_TLS = threading.local()            # .gate: the gate whose step burst this thread is inside


def arriving() -> bool:
    """A request is on its way in: lanes end the step after the cycle they are in (conc.py, 'cycle')."""
    for g in GATES:
        if g.queued or g.rendered or time.monotonic() < g.fresh_until:
            return True
    return False


class Gate:
    """The engine's executor with the three steps of a request's arrival told apart by the function submitted."""

    def __init__(self, inner, core):
        self.inner, self.core = inner, core
        self.cv = threading.Condition()
        self.queued = 0                 # prompt steps submitted and not finished
        self.rendered = deque()         # when each finished whose add_request has not come yet (monotonic)
        self.handed = deque()           # add_requests given to the step that waits for them
        self.waiting = False
        self.fresh: dict = {}           # request id -> when it stops counting as arriving
        self.fresh_until = 0.0
        self.stats = {"requests": 0, "inline": 0, "waits": 0, "wait_ms": 0.0, "expired": 0, "prompt_ms": 0.0,
                      "prompt_max": 0.0, "cut": 0}
        if "burst" in ON:
            sched = core.scheduler
            orig = sched.has_requests

            def has_requests():
                # asked between the steps of a chain (EngineCore._step_burst): no -> the chain ends there
                if self.queued and getattr(_TLS, "gate", None) is self:
                    self.stats["cut"] += 1
                    return False
                return orig()

            sched.has_requests = has_requests

    def __getattr__(self, name):        # shutdown and whatever else oMLX asks of its executor
        return getattr(self.inner, name)

    def submit(self, fn, /, *args, **kwargs):
        name = getattr(fn, "__name__", "")
        if name == "_process_chat_messages":
            with self.cv:
                self.queued += 1
            return self.inner.submit(self._prompt, fn, args, kwargs)
        if name == "add_request":
            with self.cv:
                if self.rendered:
                    self.rendered.popleft()
                self._note(args[0] if args else None)
                if self.waiting:
                    future = concurrent.futures.Future()
                    self.handed.append((fn, args, kwargs, future))
                    self.cv.notify_all()
                    return future
            return self.inner.submit(fn, *args, **kwargs)
        if name == "_step_burst":
            return self.inner.submit(self._step, fn, args, kwargs)
        return self.inner.submit(fn, *args, **kwargs)

    # --- on the model thread ---------------------------------------------------------------------------------------
    def _prompt(self, fn, args, kwargs):
        started = time.perf_counter()
        try:
            out = fn(*args, **kwargs)
        except BaseException:
            with self.cv:
                self.queued -= 1
            raise
        ms = (time.perf_counter() - started) * 1000
        with self.cv:
            self.queued -= 1
            self.rendered.append(time.monotonic())
            self.stats["prompt_ms"] += ms
            self.stats["prompt_max"] = max(self.stats["prompt_max"], ms)
        return out

    def _step(self, fn, args, kwargs):
        if self.rendered or self.handed:
            self._gate()
        _TLS.gate = self
        try:
            out = fn(*args, **kwargs)
        finally:
            _TLS.gate = None
        if self.fresh:
            self._seen(out)
        return out

    def _gate(self):
        limit = GATE_S if "gate" in ON else 0.0        # without 'gate' the step waits for nothing
        with self.cv:
            started = time.monotonic()
            while True:
                now = time.monotonic()
                while self.rendered and now - self.rendered[0] >= limit:
                    self.rendered.popleft()             # its add_request did not come (a refused request, a count)
                    self.stats["expired"] += 1
                if self.handed:
                    item = self.handed.popleft()
                    self.cv.release()
                    try:
                        self._run(item)
                    finally:
                        self.cv.acquire()
                    continue
                if not self.rendered:
                    break
                self.waiting = True
                self.cv.wait(max(0.0005, self.rendered[0] + limit - now))
            if self.waiting:
                self.waiting = False
                self.stats["waits"] += 1
                self.stats["wait_ms"] += (time.monotonic() - started) * 1000

    def _run(self, item):
        fn, args, kwargs, future = item
        if not future.set_running_or_notify_cancel():
            return
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            future.set_exception(exc)
        else:
            self.stats["inline"] += 1
            future.set_result(result)

    def _note(self, request):           # under self.cv
        self.stats["requests"] += 1
        rid = getattr(request, "request_id", None)
        if rid is not None and HOLD_S > 0:
            until = time.monotonic() + HOLD_S
            self.fresh[rid] = until
            self.fresh_until = max(self.fresh_until, until)
        n = self.stats["requests"]
        if LOG_EVERY and n % LOG_EVERY == 0:
            s = self.stats
            log.warning("inkling-kernels: join: %d requests; add_request run before the step it would have waited "
                        "for: %d; steps that waited %d (%.1f ms each), renders given up on %d; prompt step on the "
                        "model thread %.1f ms each, longest %.0f; chains ended for an arrival %d",
                        n, s["inline"], s["waits"], s["wait_ms"] / max(s["waits"], 1), s["expired"],
                        s["prompt_ms"] / n, s["prompt_max"], s["cut"])

    def _seen(self, outputs):
        try:
            done = [item.request_id for out in outputs for item in (out.outputs or ())
                    if item.request_id in self.fresh and (item.finished or (item.new_text or "").strip())]
        except Exception:
            done = list(self.fresh)
        now = time.monotonic()
        with self.cv:
            for rid in done:
                self.fresh.pop(rid, None)
            for rid in [r for r, t in self.fresh.items() if t <= now]:
                self.fresh.pop(rid, None)
            self.fresh_until = max(self.fresh.values(), default=0.0)


def activate() -> bool:
    if not ON:
        return False
    unknown = ON - {"gate", "burst", "cycle"}
    if unknown:
        raise ValueError(f"INKLING_JOIN_FAST: unknown word(s) {sorted(unknown)}")
    from omlx import engine_core as EC

    if getattr(EC.EngineCore.__init__, "_ik_join", False):
        return True
    # what the gate tells apart by name, as oMLX 0.8.6rc1 and rc2 write it: another version fails here, loudly
    import inspect

    from omlx.engine import vlm as V

    assert "self._mlx_executor, self.scheduler.add_request" in inspect.getsource(EC.EngineCore.add_request), \
        "EngineCore.add_request no longer hands Scheduler.add_request to the executor"
    assert "self._mlx_executor, self._step_burst" in inspect.getsource(EC.EngineCore._engine_loop), \
        "the engine loop no longer submits _step_burst"
    assert "self.scheduler.has_requests()" in inspect.getsource(EC.EngineCore._step_burst), \
        "_step_burst no longer asks has_requests between steps"
    chat = inspect.getsource(V.VLMBatchedEngine.stream_chat)
    assert "self._engine._mlx_executor" in chat and "self._process_chat_messages" in chat, \
        "stream_chat no longer hands _process_chat_messages to the executor"
    orig_init = EC.EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        try:
            inner = self._mlx_executor
            if inner is not None and not isinstance(inner, Gate):
                gate = Gate(inner, self)
                self._mlx_executor = gate
                GATES.append(gate)
        except Exception as exc:        # the engine runs as oMLX built it
            log.warning("inkling-kernels: join: executor left as is: %r", exc)

    __init__._ik_join = True
    EC.EngineCore.__init__ = __init__
    log.warning("inkling-kernels: join on (%s): add_request joins the step about to start (waits up to %.0f ms)%s%s",
                ",".join(sorted(ON)), GATE_S * 1000 if "gate" in ON else 0,
                "; a decode chain ends for an arriving request" if "burst" in ON else "",
                f"; one cycle per step while a request arrives (up to {HOLD_S * 1000:.0f} ms)" if "cycle" in ON else "")
    return True
