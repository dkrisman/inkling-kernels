"""Wave-beta scratch hook (FABLE). Put this directory in front of the repo's omlx_hook on
PYTHONPATH: it runs the repo's own sitecustomize unchanged, then installs measurement switches.
Nothing in ~/src/inkling-kernels is edited. FABLE_REPO selects the kernel tree (default: the repo).

  FABLE_PRERB=1          rollback slices precomputed before the sync (fable_prerb.py)
  FABLE_PRESTART=1       first verify visit before the token emits (fable_prestart.py)
  FABLE_GC=freeze        gc.freeze() after warm-up and rare young collections (fable_gc.py)
  FABLE_VDELAY=v:us      busy wait after layer visit v of every short forward (fable_vdelay.py)
  FABLE_DELAY_US=n       busy wait of n us on every cycle, at FABLE_DELAY_AT=head|presync
  FABLE_HEADLOG=1        host timeline of the cycle head, logged every 2000 cycles (fable_probe.py)
  INKLING_HEAD2=M        two-stage verify LM head, about M exact tokens per row (head2.py in FABLE_REPO)
  FABLE_SHADOW=exact,M   the exact head stays live; shadow heads draw a second packet per cycle with the
                         same seed and are compared on the host (fable_shadow.py; FABLE_SHADOW_OUT=file)
  FABLE_SEED=n           request i gets seed n + i and every generator is pinned to it; each request logs a
                         digest of what it generated (fable_seed.py)
"""
import os
import runpy
import sys

_REPO = os.environ.get("FABLE_REPO") or os.path.expanduser("~/src/inkling-kernels")


def _err(what, exc):
    print(f"[fable-hook] {what} disabled: {exc!r}", file=sys.stderr)


if os.environ.get("FABLE_PRERB"):
    try:
        import fable_prerb

        fable_prerb.install_inner()      # before the probe and the depth gate wrap the rollback
    except Exception as exc:  # noqa: BLE001
        _err("precomputed rollback", exc)

if os.environ.get("FABLE_PRESTART"):
    try:
        import fable_prestart

        fable_prestart.install_inner()   # the text model's own call, before the kernel hook wraps it
    except Exception as exc:  # noqa: BLE001
        _err("prestart", exc)

runpy.run_path(os.path.join(_REPO, "omlx_hook", "sitecustomize.py"), run_name="sitecustomize")

if os.environ.get("FABLE_PRERB"):
    try:
        import fable_prerb

        fable_prerb.install_outer()
    except Exception as exc:  # noqa: BLE001
        _err("precomputed rollback (outer)", exc)

if os.environ.get("FABLE_PRESTART"):
    try:
        import fable_prestart

        fable_prestart.install_outer()
    except Exception as exc:  # noqa: BLE001
        _err("prestart (outer)", exc)

if os.environ.get("INKLING_HEAD2"):      # two-stage verify LM head (head2.py in the kernel tree, FABLE_REPO)
    try:
        if _REPO not in sys.path:
            sys.path.append(_REPO)
        import head2

        head2.activate()                 # a no-op when the kernel tree's own hook has done it
    except Exception as exc:  # noqa: BLE001
        _err("two-stage head", exc)

if os.environ.get("FABLE_SHADOW"):       # both heads on every live cycle, same seed (fable_shadow.py)
    try:
        if _REPO not in sys.path:
            sys.path.append(_REPO)
        import fable_shadow

        fable_shadow.install()
    except Exception as exc:  # noqa: BLE001
        _err("shadow head", exc)

if os.environ.get("FABLE_SEED"):         # pinned randomness and a per-request digest (fable_seed.py); last, outermost
    try:
        if _REPO not in sys.path:
            sys.path.append(_REPO)
        import fable_seed

        fable_seed.install()
    except Exception as exc:  # noqa: BLE001
        _err("pinned seed", exc)

if os.environ.get("FABLE_GC"):
    try:
        import fable_gc

        fable_gc.install()
    except Exception as exc:  # noqa: BLE001
        _err("gc tuning", exc)

if os.environ.get("FABLE_VDELAY"):
    try:
        import fable_vdelay

        fable_vdelay.install()
    except Exception as exc:  # noqa: BLE001
        _err("visit delay", exc)

if os.environ.get("FABLE_DELAY_US") or os.environ.get("FABLE_HEADLOG"):
    try:
        import fable_probe

        fable_probe.install()
    except Exception as exc:  # noqa: BLE001
        _err("probe", exc)
