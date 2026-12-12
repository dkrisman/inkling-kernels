#!/usr/bin/env python3
"""kvcore M1: research/distill/recapture.py (teacher-forced replay of stored tokens) on the real PackedKV cache.

The prompt cache recapture.py builds gets kvcore.wrap(): each full-attention visit's KVCache becomes a PackedKV.
  INKLING_KV_FORMAT   profile or K:V codec names (kvcore.PROFILES / CODECS), required; a comma list gives one per
                      full-attention visit; mixN = fp8 on the first N visits and nvfp4 on the rest (mixNf: fit4)
  INKLING_KV_PACK_MIN rows before a request is packed (default 32768; 0 packs from the first chunk)
  INKLING_KV_TAIL     exact newest rows (default 1024)
  INKLING_KV_MIRROR   1 (default): attention reads the decoded shadow; 0: records and tail only, decoded on every call
Arguments are recapture.py's.
"""
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "research" / "distill")]
import mlx_lm.models.cache as C  # noqa: E402

import kvcore  # noqa: E402

FMT = os.environ["INKLING_KV_FORMAT"]
if FMT.startswith("mix"):
    _n = int(FMT[3:].rstrip("f"))
    FMT = ["fp8"] * _n + ["fit4" if FMT.endswith("f") else "nvfp4"] * (8 - _n)
elif "," in FMT:
    FMT = FMT.split(",")
MIRROR = os.environ.get("INKLING_KV_MIRROR", "1") != "0"
_make = C.make_prompt_cache
C.make_prompt_cache = lambda model, *a, **k: kvcore.wrap(_make(model, *a, **k), FMT, mirror=MIRROR)
print(f"[kvcore] PackedKV {FMT}, pack_min {os.environ.get('INKLING_KV_PACK_MIN', '32768')}, "
      f"tail {os.environ.get('INKLING_KV_TAIL', '1024')}, mirror {MIRROR}", flush=True)
import recapture  # noqa: E402

recapture.main()
