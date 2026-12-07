#!/usr/bin/env python3
"""Run research/batched/fwd_host.py with oMLX inkling2 kernels module constants overridden.
  KN_SET="_WINDOW_ROWS_MAX=0,_VERIFY_MAX_ROW_GROUPS=0" <omlx python> -I fwd_variant.py 16 32
"""
import os, runpy, sys
from omlx.patches.inkling2 import kernels as KN
for kv in filter(None, os.environ.get("KN_SET", "").split(",")):
    k, v = kv.split("="); assert hasattr(KN, k), k; setattr(KN, k, int(v))
fwd = os.path.expanduser("~/src/inkling-kernels/research/batched/fwd_host.py")
sys.argv = [fwd] + sys.argv[1:]
runpy.run_path(fwd, run_name="__main__")
