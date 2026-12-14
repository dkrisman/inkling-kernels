#!/usr/bin/env python3
"""joinfast.py's gate on a stand-in engine (CPU; no model, no oMLX): which of a request's hand-offs runs when.

A single-thread executor plays the model thread; `_process_chat_messages`, `add_request` and `_step_burst` are
plain functions with those names that log their order.

  python3 tests/test_joinfast.py
"""
import concurrent.futures
import os
import sys
import threading
import time
from pathlib import Path

os.environ["INKLING_JOIN_FAST"] = "gate,burst,cycle"
os.environ["INKLING_JOIN_GATE_MS"] = "200"
os.environ["INKLING_JOIN_HOLD_MS"] = "300"
os.environ["INKLING_JOIN_LOG"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joinfast as J  # noqa: E402

FAILS = []
CHECKS = [0]
threads = []                # the thread every add_request ran on


def check(name, ok, detail=""):
    CHECKS[0] += 1
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


class Item:
    def __init__(self, rid, text="", finished=False):
        self.request_id, self.new_text, self.finished = rid, text, finished


class Out:
    def __init__(self, items):
        self.outputs = items


class Request:
    def __init__(self, rid):
        self.request_id = rid


class Sched:
    def has_requests(self):
        return True


class Core:
    def __init__(self):
        self.scheduler = Sched()


def setup():
    log = []
    inner = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    core = Core()
    gate = J.Gate(inner, core)
    J.GATES[:] = [gate]

    def _process_chat_messages(tag, sleep=0.0):
        time.sleep(sleep)
        log.append(("prompt", tag))
        return tag

    def add_request(request):
        log.append(("add", request.request_id))
        threads.append(threading.current_thread().name)
        return request.request_id

    def _step_burst(tag, sleep=0.0, items=()):
        log.append(("step", tag))
        time.sleep(sleep)
        return [Out(list(items))]

    return log, inner, core, gate, _process_chat_messages, add_request, _step_burst


# 1. the add arrives after the next step was submitted: it runs before that step
log, inner, core, gate, prompt, add, step = setup()
f0 = gate.submit(step, "k", 0.05)
fp = gate.submit(prompt, "a")
f0.result()
f1 = gate.submit(step, "k+1")           # the engine loop is faster than the request's coroutine
fp.result()
time.sleep(0.01)
fa = gate.submit(add, Request("a"))
check("the add's future resolves", fa.result(timeout=2) == "a")
f1.result(timeout=2)
check("order: step, prompt, add, step", log == [("step", "k"), ("prompt", "a"), ("add", "a"), ("step", "k+1")], str(log))
check("the add ran inside the waiting step", gate.stats["inline"] == 1 and gate.stats["waits"] == 1)
check("the wait was short", gate.stats["wait_ms"] < 150, str(gate.stats["wait_ms"]))
check("it ran on the model thread", threads[-1].startswith("ThreadPoolExecutor"), threads[-1])
inner.shutdown()

# 2. no add comes (a refused request): the step runs after the gate's limit, once
log, inner, core, gate, prompt, add, step = setup()
gate.submit(prompt, "b").result()
t = time.monotonic()
gate.submit(step, "s1").result(timeout=2)
waited = time.monotonic() - t
check("a render without an add holds one step for the limit", 0.15 < waited < 0.6, f"{waited:.3f}")
t = time.monotonic()
gate.submit(step, "s2").result(timeout=2)
check("and no later step", time.monotonic() - t < 0.05 and gate.stats["expired"] == 1, str(gate.stats))
inner.shutdown()

# 3. an add with no step waiting goes to the executor as before; an add that was not rendered here too
log, inner, core, gate, prompt, add, step = setup()
gate.submit(prompt, "c").result()
gate.submit(add, Request("c")).result(timeout=2)
gate.submit(add, Request("plain")).result(timeout=2)
t = time.monotonic()
gate.submit(step, "s").result(timeout=2)
check("add before the step is submitted: nothing waits", time.monotonic() - t < 0.05 and gate.stats["waits"] == 0
      and gate.stats["inline"] == 0, str(gate.stats))
check("order kept", log == [("prompt", "c"), ("add", "c"), ("add", "plain"), ("step", "s")], str(log))
inner.shutdown()

# 4. two requests rendered before one step: both adds run before it
log, inner, core, gate, prompt, add, step = setup()
gate.submit(prompt, "d").result()
gate.submit(prompt, "e").result()
fs = gate.submit(step, "s")
time.sleep(0.01)
fd = gate.submit(add, Request("d"))
time.sleep(0.01)
fe = gate.submit(add, Request("e"))
fs.result(timeout=2)
check("two adds before one step", [x for x in log if x[0] != "prompt"] == [("add", "d"), ("add", "e"), ("step", "s")]
      and fd.result() == "d" and fe.result() == "e", str(log))
inner.shutdown()

# 5. an add that raises: the exception reaches its caller, the step still runs
log, inner, core, gate, prompt, add, step = setup()


def add_request(request):   # noqa: F811
    raise ValueError("refused")


gate.submit(prompt, "f").result()
fs = gate.submit(step, "s")
time.sleep(0.01)
ff = gate.submit(add_request, Request("f"))
try:
    ff.result(timeout=2)
    raised = False
except ValueError:
    raised = True
check("a refused add raises at its caller", raised)
check("the step runs after it", fs.result(timeout=2) is not None and log[-1] == ("step", "s"), str(log))
inner.shutdown()

# 6. a cancelled add is skipped
log, inner, core, gate, prompt, add, step = setup()
gate.submit(prompt, "g").result()
hold = threading.Event()
orig_run = gate._run


def slow_run(item):
    hold.wait(1)
    return orig_run(item)


gate._run = slow_run
fs = gate.submit(step, "s")
time.sleep(0.01)
fg = gate.submit(add, Request("g"))
cancelled = fg.cancel()
hold.set()
fs.result(timeout=2)
check("a cancelled add does not run", cancelled and ("add", "g") not in log, str(log))
inner.shutdown()

# 7. arriving(): while a prompt is queued or rendered, and after the add until the request shows text
log, inner, core, gate, prompt, add, step = setup()
check("idle: nothing arriving", not J.arriving())
block = gate.submit(step, "busy", 0.1)
fp = gate.submit(prompt, "h")
check("prompt queued: arriving", J.arriving())
block.result()
fp.result()
check("rendered: arriving", J.arriving())
gate.submit(add, Request("h")).result(timeout=2)
check("added, no text yet: arriving", J.arriving())
gate.submit(step, "s1", 0.0, [Item("h", "")]).result(timeout=2)
check("a step without text: still arriving", J.arriving())
gate.submit(step, "s2", 0.0, [Item("h", "Hello")]).result(timeout=2)
check("first text: no longer arriving", not J.arriving())
gate.submit(prompt, "i").result()
gate.submit(add, Request("i")).result(timeout=2)
time.sleep(0.35)
check("no text within the hold time: no longer arriving", not J.arriving())
inner.shutdown()

# 8. a decode chain ends when a prompt is queued (has_requests on the model thread, inside a step only)
log, inner, core, gate, prompt, add, step = setup()
seen = {}


def _step_burst(tag):       # noqa: F811
    seen["before"] = core.scheduler.has_requests()
    fq = gate.submit(prompt, "j")           # queued behind this step
    seen["during"] = core.scheduler.has_requests()
    seen["future"] = fq
    return [Out([])]


gate.submit(_step_burst, "chain").result(timeout=2)
seen["future"].result(timeout=2)
check("inside a step: yes without a queued prompt, no with one", seen["before"] is True and seen["during"] is False, str(seen))
check("outside a step the scheduler's own answer", core.scheduler.has_requests() is True and gate.stats["cut"] == 1)
inner.shutdown()

# 9. everything else passes through, and so do the executor's other attributes
log, inner, core, gate, prompt, add, step = setup()
check("other functions pass through", gate.submit(lambda: 7).result(timeout=2) == 7)
check("shutdown reaches the executor", gate.shutdown == inner.shutdown)
inner.shutdown()

print(f"{'PASS' if not FAILS else 'FAIL'}: {CHECKS[0] - len(FAILS)} of {CHECKS[0]} checks")
sys.exit(1 if FAILS else 0)
