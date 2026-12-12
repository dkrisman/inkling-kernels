"""Install custom Inkling 2 kernels into oMLX's model lazily, on each model's first forward."""
import logging
import os
import sys

log = logging.getLogger("inkling_kernels")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def activate(names: str) -> None:
    if _REPO not in sys.path:
        sys.path.append(_REPO)
    from omlx.patches.inkling2 import model as M

    wanted = [n for n in names.split(",") if n]
    orig = M.Inkling2TextModel.__call__

    def call(self, *args, **kwargs):
        if not self.__dict__.get("_inkling_kernels_done"):
            object.__setattr__(self, "_inkling_kernels_done", True)
            for name in wanted:
                mod = __import__(name)
                n = mod.install_text_model(self)
                log.warning("inkling-kernels: %s installed on %d layers", name, n)
        return orig(self, *args, **kwargs)

    M.Inkling2TextModel.__call__ = call
    log.warning("inkling-kernels: hook active (%s)", ",".join(wanted))
    if "kvpack" in wanted:      # its prompt-cache patches must be in place before oMLX opens the cache (kvpack.activate)
        try:
            import kvpack

            kvpack.activate()
        except Exception as exc:  # noqa: BLE001 (the first forward's install then says what is missing)
            log.warning("inkling-kernels: kvpack: start-up patches failed (%r)", exc)
