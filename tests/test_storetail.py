#!/usr/bin/env python3
"""storetail.py: which boundary snapshot a store ends on. CPU only.

  $OMLX_PY -I tests/test_storetail.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import omlx.scheduler as SCH  # noqa: E402

import storetail  # noqa: E402

bad = total = 0
B = 2048


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


def pick(counts, total_tokens, stop_at=0, shared=(0,), system_tail=False, on=True):
    storetail._TLS.on = on
    try:
        return SCH.select_boundary_terminal(counts, total_tokens, B, stop_at=stop_at, shared_ends=set(shared), system_tail=system_tail)
    finally:
        storetail._TLS.on = False


stock = SCH.select_boundary_terminal
# a prompt of 5,000 tokens (tail snapshot at 4,999), boundaries at 2,048 and 4,096, a reply that passes 6,144
counts = [2048, 4096, 4999, 6144]
check("stock oMLX ends the store inside the reply", stock(counts, 6500, B, stop_at=0, shared_ends={0}, system_tail=False)[:2] == (6144, False))
assert storetail.activate()
check("activate replaces the selection and wraps the store override", SCH.select_boundary_terminal is not stock
      and SCH.Scheduler._get_boundary_store_override is not storetail._ORIG["override"])
check("an Inkling store ends at the prompt", pick(counts, 6500)[:2] == (4999, True) and pick(counts, 6500)[2] == [2048, 4096])
check("another model's store is as before", pick(counts, 6500, on=False)[:2] == (6144, False))
check("a reply that stays inside the block: the tail, as before", pick([2048, 4096, 4999], 5300)[:2] == (4999, True))
check("a prompt that ends on the block grid has no tail: as before", pick([2048, 4096, 6144], 6500)[:2] == (6144, False))
check("a shared end (system prefix, branch point) is not the prompt's tail", pick([2048, 3000, 4096], 4500, shared=(3000,))[:2] == (4096, False))
check("an earlier stop marker stays", pick(counts, 6500, stop_at=4500)[:2] == (4096, False))
check("the system-tail store is untouched", pick([2048, 3000, 4096, 4999, 6144], 6500, shared=(3000,), system_tail=True)
      == stock([2048, 3000, 4096, 4999, 6144], 6500, B, stop_at=0, shared_ends={3000}, system_tail=True))
check("counted", storetail.STATS["moved"] >= 1 and storetail.STATS["tokens"] >= 4999 - 4096)
print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
