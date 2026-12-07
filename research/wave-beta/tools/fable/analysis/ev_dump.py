"""Dump the host event log of a few steady cycles (cycle_probe INKLING_PROBE=4).
usage: ev_dump.py EVDIR [first_cycle] [n_cycles]"""
import glob, sys
import numpy as np
EVENTS = {1: "sync", 2: "cycle_in", 3: "cycle_out", 4: "verify_in", 5: "verify_out",
          6: "predraft_in", 7: "predraft_out", 8: "chain_in", 9: "chain_out", 10: "rollback_in",
          11: "rollback_out", 12: "async_eval_in", 13: "async_eval_out", 14: "gc_start", 15: "gc_stop",
          16: "eval_in", 17: "eval_out"}
fs = sorted(glob.glob(sys.argv[1] + "/ev_*.npz"))
z = [np.load(f) for f in fs]
code = np.concatenate([x["code"] for x in z]); t = np.concatenate([x["t"] for x in z]); cpu = np.concatenate([x["cpu"] for x in z])
print("events", len(code), "counts:", {EVENTS[int(c)]: int(n) for c, n in zip(*np.unique(code, return_counts=True))})
vin = np.where(code == 4)[0]
c0 = int(sys.argv[2]) if len(sys.argv) > 2 else len(vin) // 2
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
for i in range(vin[c0], vin[c0 + n]):
    rel = (t[i] - t[vin[c0]]) / 1e3
    print(f"{rel:9.0f} us  cpu {(cpu[i]-cpu[vin[c0]])/1e3:8.0f}  {EVENTS[int(code[i])]}")
