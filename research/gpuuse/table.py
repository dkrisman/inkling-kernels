"""GPU samples (macmon, 200 ms; ioreg, 1 s) per load window of gpu_use.sh (E137). usage: table.py OUT
A window runs from the last first token + 0.5 s to the first request that finishes, so every request is decoding in it."""
import json, os, sys
from datetime import datetime
out = sys.argv[1]
mm = []
for line in open(os.path.join(out, "macmon.jsonl")):
    try:
        d = json.loads(line)
    except ValueError:
        continue
    mm.append((datetime.fromisoformat(d["timestamp"]).timestamp(), d))
io = []
for line in open(os.path.join(out, "ioreg.txt")):
    p = line.split()
    if len(p) >= 3:
        io.append((int(p[0]), max(int(x.split("=")[1]) for x in p[3::3] + [p[-1]] if "=" in x)))
wins = [json.loads(l) for l in open(os.path.join(out, "windows.jsonl"))]
if wins and "long" in wins[0]:      # drive_long.py: a prefill window and a decode window per prompt
    for w in wins:
        for name, a, b in (("prefill", w["t0"] + 1, w["first"]), ("decode", w["first"] + 0.5, w["first"] + (w["new"] - 1) / w["decode_tps"])):
            s = [d for t, d in mm if a + 0.2 <= t <= b]
            p = sorted(d["gpu_power"] for d in s)
            rate = f"{w['prefill_tps']:.0f}" if name == "prefill" else f"{w['decode_tps']:.1f}"
            print(f"{w['long']} prompt tokens, {name} ({rate} tok/s): GPU active {100 * sum(d['gpu_active_ratio'] for d in s) / len(s):.1f}% "
                  f"(lowest sample {100 * min(d['gpu_active_ratio'] for d in s):.1f}), {sum(d['gpu_freq_mhz'] for d in s) / len(s):.0f} MHz, "
                  f"GPU power mean {sum(p) / len(p):.1f} W (p10 {p[len(p) // 10]:.0f}, median {p[len(p) // 2]:.0f}, p90 {p[9 * len(p) // 10]:.0f}, max {p[-1]:.0f}), "
                  f"P cores active {100 * sum(d['pcpu_active_ratio'] for d in s) / len(s):.1f}%, GPU memory in use (whole machine) max "
                  f"{max(d['gpu_mem_in_use'] for d in s) / 2**30:.1f} GB, server footprint peak {w['peak_gb']:.1f} GB, {len(s)} samples")
    sys.exit()
def mean(v): return sum(v) / len(v) if v else float("nan")
print("requests round | tok/s total | GPU active % mean (min) | scaled % | GPU MHz | GPU W | ioreg util % | host cores | P-core active % | GPU mem GB max | samples")
agg = {}
for w in wins:
    if w["n"] == 0:
        a, b = w["t0"], w["t1"]
    else:
        a = w["t0"] + max(1.0, w["ttft_max"] + 0.5); b = w["first_done"]
    s = [d for t, d in mm if a + 0.2 <= t <= b]
    u = [v for t, v in io if a + 1 <= t <= b]
    if not s:
        print(w["n"], w["round"], "no samples"); continue
    row = dict(act=100 * mean([d["gpu_active_ratio"] for d in s]), amin=100 * min(d["gpu_active_ratio"] for d in s),
               sc=100 * mean([d["gpu_scaled_ratio"] for d in s]), mhz=mean([d["gpu_freq_mhz"] for d in s]), w=mean([d["gpu_power"] for d in s]),
               io=mean(u), cores=w["cpu_s"] / (w["t1"] - w["t0"]), pc=100 * mean([d["pcpu_active_ratio"] for d in s]),
               mem=max(d["gpu_mem_in_use"] for d in s) / 2**30, tps=w.get("agg_tps", 0.0), k=len(s))
    print(f"{w['n']:>3} {w['round']} | {row['tps']:6.1f} | {row['act']:5.1f} ({row['amin']:5.1f}) | {row['sc']:5.1f} | {row['mhz']:5.0f} | {row['w']:5.1f} | "
          f"{row['io']:5.1f} | {row['cores']:.2f} | {row['pc']:4.1f} | {row['mem']:5.1f} | {row['k']}")
    if w["round"] > 0:
        agg.setdefault(w["n"], []).append(row)
print("\nmeans over the measured rounds (round 0 is the warm-up):")
for n, rs in sorted(agg.items()):
    print(f"{n:>3} | " + " | ".join(f"{k} {mean([r[k] for r in rs]):.1f}" for k in ("tps", "act", "amin", "sc", "mhz", "w", "io", "cores", "pc", "mem")))
