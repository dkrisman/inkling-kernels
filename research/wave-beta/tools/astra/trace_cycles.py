"""Price Metal intervals per complete verify cycle using probe-4 cycle entry and command submission times."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "kernels"))
from trace_gpu import rows


def union(intervals):
    merged = []
    for start, end, cb in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end, cb])
    return merged


def calls(codes, t, cpu, enter):
    intervals = []
    begin = None
    for code, now, used in zip(codes, t, cpu):
        if code == enter:
            begin = now, used
        if code == enter + 1 and begin is not None:
            intervals.append((begin[0], now, used - begin[1]))
            begin = None
    return np.array(intervals)


def analyze(base, pid, codes, uptime, cpu):
    times = uptime - int(base.with_suffix(".offset").read_text())
    own, others = [], []
    def is_side(row):
        process = row.get("process")
        return process is not None and (process.get("fmt") or "").endswith(f"({pid})")
    for row in rows(str(base) + ".xml"):
        start = int(row["start"].text)
        cb = row.get("cmdbuffer-id")
        entry = (start, start + int(row["duration"].text), int(cb.text) if cb is not None and cb.text else -1)
        (own if is_side(row) else others).append(entry)
    own = union(own)
    others = union(others)
    commits = {}
    for row in rows(str(base) + "-metal-application-command-buffer-submissions.xml"):
        if is_side(row):
            commits[int(row["cmdbuffer-id"].text)] = int(row["start"].text) + int(row["duration"].text)
    entries = times[(codes == 2) & (times >= own[0][0]) & (times <= own[-1][1])]
    n = len(entries) - 1
    assert n > 20 and np.max(np.diff(entries)) < 100e6, "trace must contain continuous decode"
    lo, hi = entries[[0, -1]]
    span = hi - lo
    verify = calls(codes, times, cpu, 4)
    verify_sample = verify[(verify[:, 0] >= lo) & (verify[:, 1] <= hi)]
    ns = defaultdict(float)
    phases = defaultdict(float)
    cnt = defaultdict(int)
    for (_, left, _), (right, _, cb) in zip(own, own[1:]):
        a, b = max(lo, left), min(hi, right)
        if b <= a:
            continue
        width = right - left
        ns["all_gaps"] += b-a
        if width < 500:
            ns["sub_0.5"] += b-a
            continue
        ns["process_gap"] += b-a
        for start, end, _ in others:
            if start >= b:
                break
            if end > a:
                ns["overlap_other"] += max(0, min(b, end) - max(a, start))
        if width < 20000:
            ns["small"] += b-a
            continue
        ns["large"] += b-a
        cnt["large"] += 1
        commit = commits.get(cb)
        if commit is None:
            ns["unmatched"] += b-a
        elif commit <= left:
            ns["queued"] += b-a
        else:
            wait = min(b, max(a, commit)) - a
            ns["late"] += wait
            ns["restart"] += b-a-wait
        i = np.searchsorted(verify[:, 0], left, side="right") - 1
        if i >= 0 and left < verify[i, 1]:
            phase = "early_verify" if left - verify[i, 0] < 1500000 else "later_verify"
        else:
            phase = "outside_verify"
        phases[phase] += b-a
    busy = span - ns["all_gaps"]
    assert abs(ns["large"] - sum(ns[k] for k in ("queued", "late", "restart", "unmatched"))) < 1
    assert abs(ns["process_gap"] - ns["large"] - ns["small"]) < 1
    assert ns["overlap_other"] <= ns["process_gap"] and busy > 0
    data = {k: round(ns[k]/n/1e3, 2) for k in
            ("process_gap","overlap_other","small","late","restart","queued","unmatched")}
    data.update({k: round(phases[k]/n/1e3, 2) for k in ("early_verify","later_verify","outside_verify")})
    print(f"{base.name:<8} cycles={n} settle_calls={sum((codes==1)&(times>=lo)&(times<hi))} "
          f"cycle_ms={span/n/1e6:.3f} GPU_busy_ms={busy/n/1e6:.3f} "
          f"process_gap_pct={100*ns['process_gap']/span:.2f} "
          f"verify_CPU_ms={np.mean(verify_sample[:,2])/1e6:.3f} gaps_ge_20us={cnt['large']}")
    print("  microseconds per cycle " + " ".join(f"{k}={v}" for k,v in data.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path)
    opts = parser.parse_args()
    events = sorted((opts.traces / "events").glob("ev_*.npz"))
    pids = {p.stem.split("_")[1] for p in events}
    assert len(pids) == 1
    columns = [[] for _ in range(3)]
    for p in events:
        with np.load(p) as z:
            for buf, key in zip(columns, ("code", "t", "cpu")):
                buf.append(z[key])
    cols = [np.concatenate(x) for x in columns]
    for name in ("code", "prose", "explain", "longctx"):
        analyze(opts.traces / name, next(iter(pids)), *cols)


if __name__ == "__main__":
    main()
