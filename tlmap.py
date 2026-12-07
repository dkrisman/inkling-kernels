"""Per-thread mutable mappings for per-cycle module state.

The verify cycle's wrappers (depthgate, head2) keep a cycle's context in module dicts. That was
safe while one generation thread ran every cycle; whole-cycle lanes (omlx_hook/conc.py,
INKLING_CONC=cycles:N) run several requests' cycles at once on worker threads, so each thread
gets its own copy. On a single thread nothing changes.
"""
from __future__ import annotations

import threading
from collections.abc import MutableMapping


class TLMap(MutableMapping):
    """A dict per thread, each starting as ``factory()``."""

    def __init__(self, factory=dict):
        self._factory = factory
        self._local = threading.local()

    def _d(self) -> dict:
        try:
            return self._local.d
        except AttributeError:
            d = self._local.d = self._factory()
            return d

    def __getitem__(self, key):
        return self._d()[key]

    def __setitem__(self, key, value):
        self._d()[key] = value

    def __delitem__(self, key):
        del self._d()[key]

    def __iter__(self):
        return iter(self._d())

    def __len__(self):
        return len(self._d())

    def __bool__(self):
        return bool(self._d())

    def get(self, key, default=None):
        return self._d().get(key, default)

    def update(self, *a, **kw):
        self._d().update(*a, **kw)

    def clear(self):
        self._d().clear()

    def __repr__(self):
        return f"TLMap({self._d()!r})"
