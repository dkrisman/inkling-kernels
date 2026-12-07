#!/usr/bin/env python3
"""A GPU turn-taking lock for research agents sharing this machine (wave gamma).

One GPU benchmark at a time: two at once make both wrong, and side servers share port 8011. Every
command that runs the model on the GPU (side servers, A/Bs, in-model timings, captures, fidelity
checks) holds this lock for its whole run. CPU-only work (offline analysis of captures, reading
sources) does not need it. Production (port 8000) is the owner's and is not governed by it.

  tools/gpulock.py run --who NEON --note "K2E variant A/B" [--eta 20] -- tools/ab_host.sh 4 "base:" "x:INKLING_X=1"
  tools/gpulock.py status
  tools/gpulock.py wait-free            (block until nobody holds or waits; for CPU work that
                                         wants a quiet GPU, e.g. timing-sensitive analysis)

  from gpulock import gpu_lock          (in your own scripts, with tools/ on sys.path)
  with gpu_lock("NEON", "decode_bench rows 4"):
      ...

How it works:
- The lock is `fcntl.flock` on LOCKDIR/gpu.lock: exclusive, and released by the kernel when the
  holding process exits for any reason (crash, kill -9), so a dead holder never blocks the rest.
- Turns are first come, first served: a waiter writes a ticket (time, pid, who, note) to
  LOCKDIR/queue/ and takes the lock only when its ticket is the oldest live one. Tickets of dead
  processes are removed by whoever looks.
- Re-entry: the holder sets GPULOCK_HELD in the environment of what it runs, so the repo's GPU
  scripts (which take the lock themselves) do not wait on their own parent.
- Every turn is appended to LOCKDIR/log.tsv (who, note, command, wait, hold, exit code, the
  AGXResource count before and after; a count that grows by more than 2,000 across a turn is
  flagged, see the GPU-resource leak).
- A holder past its --eta (minutes, default 30) is shown as overdue in `status`; nothing is killed.
"""

import argparse
import contextlib
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time

LOCKDIR = os.environ.get("GPULOCK_DIR") or os.path.expanduser("~/.cache/inkling-kernels/gpu-lock")
LOCK = os.path.join(LOCKDIR, "gpu.lock")
HOLDER = os.path.join(LOCKDIR, "holder.json")
QUEUE = os.path.join(LOCKDIR, "queue")
LOG = os.path.join(LOCKDIR, "log.tsv")
POLL = 2.0
LEAK_WARN = 2000


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _agx() -> int | None:
    try:
        out = subprocess.run(["ioclasscount", "AGXResource"], capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().split("=")[-1])
    except Exception:  # noqa: BLE001
        return None


def _tickets() -> list[tuple[float, int, dict]]:
    """Live tickets, oldest first; removes those of dead processes."""
    out = []
    for name in os.listdir(QUEUE):
        path = os.path.join(QUEUE, name)
        try:
            with open(path) as fh:
                t = json.load(fh)
        except (OSError, ValueError):
            continue
        if not _alive(int(t["pid"])):
            with contextlib.suppress(OSError):
                os.remove(path)
            continue
        out.append((float(t["t"]), int(t["pid"]), t))
    return sorted(out, key=lambda x: (x[0], x[1]))


def _fmt_age(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


@contextlib.contextmanager
def gpu_lock(who: str, note: str = "", eta_min: float = 30.0, command: str = "", quiet: bool = False):
    """Hold the GPU for the duration of the block (re-entrant across processes via GPULOCK_HELD)."""
    if os.environ.get("GPULOCK_HELD"):
        yield None
        return
    os.makedirs(QUEUE, exist_ok=True)
    me = {"t": time.time(), "pid": os.getpid(), "who": who, "note": note, "eta_min": eta_min,
          "command": command}
    ticket = os.path.join(QUEUE, f"{me['t']:.6f}-{os.getpid()}.json")
    with open(ticket, "w") as fh:
        json.dump(me, fh)
    fd = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    t0, said = time.time(), False
    try:
        while True:
            q = _tickets()
            if q and q[0][1] == os.getpid():
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    pass
            if not said and not quiet:
                ahead = [t for _, p, t in q if p != os.getpid()]
                h = _holder()
                print(f"[gpulock] {who}: waiting for the GPU"
                      + (f" (held by {h['who']}: {h['note']}, {_fmt_age(time.time() - h['since'])})" if h else "")
                      + (f"; {len(ahead)} ahead in the queue" if ahead else ""), file=sys.stderr, flush=True)
                said = True
            time.sleep(POLL)
        waited = time.time() - t0
        with contextlib.suppress(OSError):
            os.remove(ticket)
        agx0 = _agx()
        h = {**me, "since": time.time(), "agx_before": agx0}
        with open(HOLDER, "w") as fh:
            json.dump(h, fh)
        if not quiet:
            print(f"[gpulock] {who}: GPU acquired after {_fmt_age(waited)}", file=sys.stderr, flush=True)
        os.environ["GPULOCK_HELD"] = f"{who}:{os.getpid()}"
        rc = {"code": None}
        try:
            yield rc
        finally:
            os.environ.pop("GPULOCK_HELD", None)
            held = time.time() - h["since"]
            agx1 = _agx()
            leak = (agx0 is not None and agx1 is not None and agx1 - agx0 > LEAK_WARN)
            with open(LOG, "a") as fh:
                fh.write("\t".join(str(x) for x in (
                    time.strftime("%Y-%m-%d %H:%M:%S"), who, note.replace("\t", " "), command.replace("\t", " "),
                    f"{waited:.0f}", f"{held:.0f}", rc["code"], agx0, agx1, "LEAK?" if leak else "")) + "\n")
            with contextlib.suppress(OSError):
                os.remove(HOLDER)
            if leak and not quiet:
                print(f"[gpulock] {who}: AGXResource grew {agx0} -> {agx1} during this turn; check for a leaked "
                      "server or an unsettled MLX buffer pool before the next run", file=sys.stderr)
            if not quiet:
                print(f"[gpulock] {who}: GPU released after {_fmt_age(held)}", file=sys.stderr, flush=True)
    finally:
        with contextlib.suppress(OSError):
            os.remove(ticket)
        os.close(fd)   # releases the flock


_PROCESS_HOLD = []


def hold_for_process(note: str = "", eta_min: float = 30.0) -> None:
    """Hold the GPU until this process exits (for scripts that load the model: decode_bench.load()).
    Re-entrant (GPULOCK_HELD); `who` comes from GPULOCK_WHO, else "unnamed"."""
    if os.environ.get("GPULOCK_HELD") or _PROCESS_HOLD:
        return
    import atexit
    who = os.environ.get("GPULOCK_WHO") or "unnamed"
    cm = gpu_lock(who, note or " ".join(sys.argv)[:80], eta_min, shlex.join(sys.argv))
    cm.__enter__()
    _PROCESS_HOLD.append(cm)
    atexit.register(lambda: cm.__exit__(None, None, None))


def _holder() -> dict | None:
    try:
        with open(HOLDER) as fh:
            h = json.load(fh)
    except (OSError, ValueError):
        return None
    return h if _alive(int(h["pid"])) else None


def status() -> int:
    os.makedirs(QUEUE, exist_ok=True)
    h = _holder()
    now = time.time()
    if h:
        age = now - h["since"]
        over = age > 60 * float(h.get("eta_min") or 30)
        print(f"held by {h['who']} (pid {h['pid']}) for {_fmt_age(age)}{'  OVERDUE (past its eta of ' + str(h.get('eta_min')) + ' min)' if over else ''}")
        print(f"  {h.get('note', '')}")
        if h.get("command"):
            print(f"  $ {h['command']}")
    else:
        print("free")
    q = [t for _, p, t in _tickets() if not h or p != int(h["pid"])]
    for i, t in enumerate(q, 1):
        print(f"waiting {i}: {t['who']} for {_fmt_age(now - float(t['t']))}: {t.get('note', '')}")
    if os.path.exists(LOG):
        lines = open(LOG).read().splitlines()[-5:]
        if lines:
            print("last turns (time, who, note, command, wait s, hold s, exit, AGX before, after):")
            for line in lines:
                print("  " + line.replace("\t", " | "))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a command holding the GPU")
    r.add_argument("--who", default=os.environ.get("GPULOCK_WHO", ""), help="agent name (or GPULOCK_WHO)")
    r.add_argument("--note", default="", help="what the turn is for")
    r.add_argument("--eta", type=float, default=30.0, help="expected minutes (status flags overdue holders)")
    r.add_argument("argv", nargs=argparse.REMAINDER)
    sub.add_parser("status", help="who holds the GPU, who waits, the last turns")
    sub.add_parser("wait-free", help="block until the GPU is free and nobody waits")
    a = ap.parse_args()
    if a.cmd == "status":
        return status()
    if a.cmd == "wait-free":
        os.makedirs(QUEUE, exist_ok=True)
        while _holder() or _tickets():
            time.sleep(POLL)
        return 0
    argv = a.argv[1:] if a.argv and a.argv[0] == "--" else a.argv
    if not argv:
        ap.error("run needs a command after --")
    if not a.who:
        ap.error("say who you are: --who NAME or GPULOCK_WHO=NAME")
    cmd = shlex.join(argv)
    with gpu_lock(a.who, a.note or cmd[:80], a.eta, cmd) as rc:
        p = subprocess.run(argv)
        if rc is not None:
            rc["code"] = p.returncode
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
