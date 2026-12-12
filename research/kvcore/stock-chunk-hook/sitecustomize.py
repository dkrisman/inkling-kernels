"""Measurement only (research/kvcore/upstream.sh, arms chunkN): stock oMLX with its Inkling flash-decode kernels'
keys per partial for full-attention layers (omlx.patches.inkling2.kernels._DECODE_CHUNK, 1,024 as released) set to
STOCK_DECODE_CHUNK. Nothing else of this repo is loaded. The constant is set when oMLX imports the module."""
import importlib.abc
import importlib.util
import os
import sys

_N = int(os.environ.get("STOCK_DECODE_CHUNK", "0") or 0)
_NAME = "omlx.patches.inkling2.kernels"


class _Loader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        was = module._DECODE_CHUNK
        module._DECODE_CHUNK = _N
        print(f"inkling-kernels: measurement hook: oMLX's _DECODE_CHUNK {was} -> {_N}", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _NAME:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


if _N:
    sys.meta_path.insert(0, _Finder())
