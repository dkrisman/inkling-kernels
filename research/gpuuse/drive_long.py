"""One long prompt, cold: a window for the prefill and one for the decode after it. usage: drive_long.py OUT PID SIZES _"""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvcore"))
import long_ctx as L   # asserts the URL is not production's; reads the API key file through chat_bench, never printed
out, pid, sizes = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
U = os.environ.get("SIDE_MODEL", "mlx-community--Inkling-2-Mini-oQ4e-mtp")
def cpu():
    t = subprocess.run(["ps", "-o", "time=", "-p", pid], capture_output=True, text=True).stdout.strip()
    s = 0.0
    for p in t.replace("-", ":").split(":"):
        s = s * 60 + float(p)
    return s
novel = open(os.path.join(L.CORPORA, "novel_en.txt"), errors="ignore").read()
L.stream(U, "Say hello in five words.", 16)
with open(os.path.join(out, "windows.jsonl"), "a") as fh:
    for k, want in enumerate(sizes):
        time.sleep(4)
        text = novel[k * 400000:k * 400000 + int(want * 3.5)] + "\n\nSummarize the text above in detail."
        c0 = cpu(); t0 = time.time()
        with L.Peak() as p:
            res = L.stream(U, text, 600)
        t1 = time.time(); c1 = cpu()
        if isinstance(res, str):
            print(want, res); continue
        pt, n, ttft, tps = res
        d = {"long": pt, "new": n, "t0": t0, "first": t0 + ttft, "t1": t1, "decode_tps": tps, "prefill_tps": pt / ttft, "cpu_s": c1 - c0, "peak_gb": p.peak}
        fh.write(json.dumps(d) + "\n"); fh.flush()
        print(f"{pt} prompt tokens: first token after {ttft:.1f} s ({pt / ttft:.0f} tok/s), then {n} new tokens at {tps:.1f} tok/s; "
              f"host CPU {(c1 - c0) / (t1 - t0):.2f} cores; footprint peak {p.peak:.1f} GB", flush=True)
