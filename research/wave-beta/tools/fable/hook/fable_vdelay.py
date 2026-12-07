"""Host busy wait after a chosen layer visit of every short forward (FABLE, wave beta).

FABLE_VDELAY=visit:us[,visit:us...]  e.g. 6:100  -> 100 us of host time right after visit 6 is
built (before any submit that follows it). Tells whether the host is on the critical path at that
point of the verify: if it is, the cycle grows by the delay; if the host is ahead there, it does
not. Uses overlap's visit counter, so it only acts inside overlap's short forwards.
"""
import logging
import os
import time

log = logging.getLogger("inkling_kernels")
SPEC = {int(a): float(b) * 1e-6 for a, b in
        (x.split(":") for x in os.environ.get("FABLE_VDELAY", "").split(",") if x)}
_DONE = {"on": False}


def install() -> None:
    """Patch overlap's inner layer call. overlap is imported at the first forward, so this hooks the
    verify entry and installs itself the first time overlap is live."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    orig_bb = bg._call_backbone_captured

    def bb(*a, **k):
        if not _DONE["on"]:
            _try_install()
        return orig_bb(*a, **k)

    bg._call_backbone_captured = bb
    log.warning("fable vdelay: %s", {v: round(us * 1e6) for v, us in SPEC.items()})


def _try_install() -> None:
    import sys

    OV = sys.modules.get("overlap")
    if OV is None or OV._ORIG_LAYER is None:
        return
    inner = OV._ORIG_LAYER

    def layer(self, h, blocks, cache=None, bank=None, tau=None):
        out = inner(self, h, blocks, cache=cache, bank=bank, tau=tau)
        v = OV._STATE["visit"]
        if v >= 0:
            d = SPEC.get(v + 1)                 # overlap numbers this visit v + 1 right after we return
            if d:
                end = time.perf_counter() + d
                while time.perf_counter() < end:
                    pass
        return out

    OV._ORIG_LAYER = layer
    _DONE["on"] = True
    log.warning("fable vdelay: installed")
