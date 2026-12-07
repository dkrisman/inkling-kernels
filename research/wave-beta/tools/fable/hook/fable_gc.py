"""Python GC tuning for the generation thread (FABLE, wave beta; measurement switch).

FABLE_GC=freeze[:gen0[:gen1[:gen2]]]: after the 200th verify call (model, kernels and drafter are
built by then) run one full collection, gc.freeze() everything alive (it is never scanned again)
and raise the thresholds (default 50000:50:100; stock is 700:10:10). The stock cycle allocates few
GC-tracked containers (about one young collection per six cycles, NOTES "GPU idle in the server
cycle"), but its full collections take 15-20 ms each.
"""
import gc
import logging
import os

log = logging.getLogger("inkling_kernels")


def install() -> None:
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    spec = os.environ.get("FABLE_GC", "").split(":")
    thr = [int(x) for x in spec[1:4]] + [50000, 50, 100][len(spec) - 1:]
    st = {"n": 0}
    orig = bg._call_backbone_captured

    def bb(*a, **k):
        st["n"] += 1
        if st["n"] == 200:
            gc.collect()
            gc.freeze()
            gc.set_threshold(*thr[:3])
            log.warning("fable gc: frozen %d objects, thresholds %s", gc.get_freeze_count(), gc.get_threshold())
        return orig(*a, **k)

    bg._call_backbone_captured = bb
    log.warning("fable gc: will freeze after 200 verify calls, thresholds %s", thr[:3])
