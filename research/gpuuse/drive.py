"""Concurrent short requests against a side server, one window per level and round (for GPU sampling).
usage: drive.py OUT PID LEVELS ROUNDS    (round 0 is a warm-up; never production)"""
import json, os, subprocess, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import concurrency_bench as c   # reads the API key file through chat_bench; never printed
URL = "http://127.0.0.1:8011"
assert ":8000" not in URL
c.MODEL_ID[0] = os.environ.get("SIDE_MODEL", "mlx-community--Inkling-2-Mini-oQ4e-mtp")
out, pid, levels, rounds = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4])
names = ["code", "prose", "explain"]

def cpu():
    t = subprocess.run(["ps", "-o", "time=", "-p", pid], capture_output=True, text=True).stdout.strip()
    s = 0.0
    for p in t.replace("-", ":").split(":"):
        s = s * 60 + float(p)
    return s

c.one(URL, c.cb.PROMPTS["code"], {}, 0)
with open(os.path.join(out, "windows.jsonl"), "a") as fh:
    def rec(d):
        fh.write(json.dumps(d) + "\n"); fh.flush()
    time.sleep(4); t0 = time.time(); c0 = cpu(); time.sleep(8)
    rec({"n": 0, "round": 1, "t0": t0, "t1": time.time(), "cpu_s": cpu() - c0})
    for rnd in range(rounds):
        for n in levels:
            time.sleep(3)
            res = [None] * n
            th = [threading.Thread(target=c.one, args=(URL, c.cb.PROMPTS[names[(i + rnd) % 3]], res, i)) for i in range(n)]
            c0 = cpu(); t0 = time.time()
            for t in th: t.start()
            for t in th: t.join()
            t1 = time.time(); c1 = cpu()
            assert all(r is not None for r in res), "a request failed"
            toks = sum(r["tokens"] for r in res)
            d = {"n": n, "round": rnd, "t0": t0, "t1": t1, "cpu_s": c1 - c0, "tokens": toks, "agg_tps": toks / (t1 - t0),
                 "stream_tps": sum(r["decode_tps"] or 0 for r in res) / n, "first_done": t0 + min(r["s"] for r in res),
                 "ttft_max": max(r["ttft"] or 0 for r in res), "distinct4_min": min(r["distinct4"] for r in res)}
            rec(d)
            print(f"n={n} round {rnd}: wall {t1 - t0:.1f} s, aggregate {d['agg_tps']:.1f} tok/s, per stream {d['stream_tps']:.1f}, "
                  f"host CPU {d['cpu_s'] / (t1 - t0):.2f} cores, distinct-4 min {d['distinct4_min']:.2f}", flush=True)
