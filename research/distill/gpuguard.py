"""GPU resource hygiene for long-running research jobs (NOTES E31).

On 29 November four gen_capture.py workers each accumulated 400,000 live IOGPU resources in ~2h40m
(about one per decoded token: attention scratch buffers whose size grows with the context, never
reused and never released, because the script never cleared MLX's buffer pool). WindowServer then
hung in the GPU driver and the Mac had to be rebooted.

oMLX's rule (omlx/cli.py, issue #300): keep MLX's cache limit high (releasing buffers on free can
release one the GPU still uses: kernel panics on M4), and empty the pool only at safe points, after
mx.synchronize(). This module does that, and checks the system-wide count of GPU resources so a job
stops itself long before the driver's trouble zone.

  settle()      mx.synchronize(); mx.clear_cache()   (call between sequences / every N steps)
  check(tag)    reads `ioclasscount AGXResource`; above LIMIT (INKLING_GPU_GUARD, default 150000; a quiet
                system with production loaded sits near 5,000) settles, waits and re-reads 3 times,
                then raises GuardTrip

The source of the 29 November burst: gen_capture prefilled through bg._call_backbone_captured, oMLX's
verify entry point, which for this model runs every row of a multi-row input with one-row decode
arithmetic (decode-exact verify): >150,000 live resources for one 2048-token chunk. Prefill now calls
the model the way oMLX's scheduler does (gen_capture.prefill_captured).
"""
import os
import subprocess

import mlx.core as mx

LIMIT = int(os.environ.get("INKLING_GPU_GUARD", "150000"))


class GuardTrip(RuntimeError):
    pass


def resources():
    """System-wide live AGXResource count (-1 if ioclasscount is unavailable)."""
    try:
        out = subprocess.run(["ioclasscount", "AGXResource"], capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().split("=")[-1])
    except Exception:
        return -1


def settle():
    mx.synchronize()
    mx.clear_cache()


def check(tag="", retries=3, wait=20):
    """The count is system-wide, so another process's brief burst can read high: settle, wait and
    re-read before stopping."""
    import time
    n = resources()
    for _ in range(retries):
        if n <= LIMIT:
            return n
        print(f"gpuguard {tag}: {n} live GPU resources > {LIMIT}; settling and re-reading in {wait}s", flush=True)
        settle()
        time.sleep(wait)
        n = resources()
    if n > LIMIT:
        raise GuardTrip(f"{tag}: {n} live GPU resources system-wide > INKLING_GPU_GUARD={LIMIT}; stopping")
    return n
