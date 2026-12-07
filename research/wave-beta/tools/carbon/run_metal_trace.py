#!/usr/bin/env python3
"""Run a Metal System Trace + INKLING_PROBE=4 event log on a side server (:8011)
with the FULL E20 + gate + shortlist production environment (live_env.sh),
then run tools/gpu_gaps.py and tools/gpu_idle.py on prose and longctx.
Never touches :8000 or ~/.omlx settings; filters out any key lines; kills :8011 on exit.
"""
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRATCH = Path("~/src/inkling-research/wave-beta/carbon-scratch")
OUT = SCRATCH / "trace-live"
EVDIR = OUT / "events"
REPO = Path("~/src/inkling-kernels")
PY = "~/.local/share/uv/tools/omlx/bin/python"
LOG_FILE = SCRATCH / "trace_live_summary.txt"


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


sys.stdout = Tee(LOG_FILE)


def port_pids(port=8011):
    r = subprocess.run(["lsof", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.strip().isdigit()]


def wait_health(timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8011/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def main():
    existing = port_pids(8011)
    if existing:
        print(f"ERROR: port 8011 already in use by {existing}; aborting.", flush=True)
        sys.exit(1)

    if OUT.exists():
        shutil.rmtree(OUT)
    EVDIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "PATH": f"{Path.home() / '.local/bin'}:/opt/homebrew/bin:{env.get('PATH', '')}",
        "PYTHONPATH": str(REPO / "omlx_hook"),
        "INKLING_KERNELS": "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap",
        "MLX_MAX_OPS_PER_BUFFER": "1000",
        "MLX_MAX_MB_PER_BUFFER": "4000",
        "INKLING_OVERLAP_EARLY": "1,2",
        "INKLING_ATTNFUSE_ATTN": "omlx",
        "INKLING_VATTN_ATTN": "omlx",
        "INKLING_MOE_FAST": "1",
        "INKLING_MOE_DD_FAST": "1",
        "INKLING_MOE_DD": "x",
        "INKLING_PREPROJ_A2": "1",
        "INKLING_FULLPROJ_A2": "3",
        "INKLING_MOE_K1N": "1",
        "INKLING_MOE_K1G": "2",
        "INKLING_DRAFT": "fuse,head4,fold8,layers4,accept",
        "INKLING_COPY_K": "7",
        "INKLING_ACCEPT_BLOCK": "1",
        "INKLING_GATE": "full",
        "INKLING_DSPARK_WEIGHTS": f"Inkling-2-Mini={Path.home() / 'models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors'}",
        "INKLING_DRAFT_SHORTLIST": str(REPO / "data/draft-shortlist-32768.npy"),
        "INKLING_PROBE": "4",
        "INKLING_PROBE_EVENTS": str(EVDIR),
    })

    side_log = open(OUT / "side.log", "w")
    srv = subprocess.Popen(
        [
            str(Path.home() / ".local/bin/omlx"),
            "serve", "--host", "127.0.0.1", "--port", "8011",
            "--model-dir", str(Path.home() / "models"), "--memory-guard-gb", "470",
        ],
        env=env,
        stdout=side_log,
        stderr=subprocess.STDOUT,
    )
    try:
        print("Waiting for side server on :8011...", flush=True)
        if not wait_health():
            print("Server failed to become healthy!", flush=True)
            sys.exit(1)
        spids = port_pids(8011)
        spid = spids[0] if spids else srv.pid
        print(f"Side server healthy (pid={spid}). Running warmup...", flush=True)

        bench_env = os.environ.copy()
        bench_env["OMLX_URL"] = "http://127.0.0.1:8011"
        model_id = "mlx-community--Inkling-2-Mini-oQ4e-mtp"
        subprocess.run(
            ["python3", "chat_bench.py", model_id, "warm-trace", "--runs", "1", "--prompts", "prose", "--max-tokens", "256"],
            cwd=str(Path.home() / "infra/bench"),
            env=bench_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=300,
        )

        prompt_windows = {}
        for p in ("code", "prose", "longctx"):
            print(f"\n=== Tracing prompt: {p} ===", flush=True)
            t_p0 = time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)
            bench_proc = subprocess.Popen(
                ["python3", "chat_bench.py", model_id, f"tr-{p}", "--runs", "1", "--prompts", p, "--max-tokens", "1536"],
                cwd=str(Path.home() / "infra/bench"),
                env=bench_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            time.sleep(2.2)
            tr_base = OUT / f"tr-{p}"
            tr_path = Path(str(tr_base) + ".trace")
            r_rec = subprocess.run(
                ["xctrace", "record", "--template", "Metal System Trace", "--attach", str(spid), "--time-limit", "2500ms", "--output", str(tr_path)],
                capture_output=True, text=True,
            )
            if r_rec.returncode != 0:
                print(f"xctrace record rc={r_rec.returncode}: {r_rec.stderr[:300]}", flush=True)
            out_bench, _ = bench_proc.communicate(timeout=300)
            t_p1 = time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)
            prompt_windows[p] = (t_p0, t_p1)
            for line in out_bench.splitlines():
                if "key" not in line.lower() and (f"tr-{p}" in line or p in line):
                    print("  bench:", line, flush=True)

            if tr_path.exists():
                with open(str(tr_base) + ".xml", "w") as xf:
                    subprocess.run(
                        ["xctrace", "export", "--input", str(tr_path), "--xpath", '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]'],
                        stdout=xf, stderr=subprocess.DEVNULL,
                    )
                with open(str(tr_base) + "-metal-application-command-buffer-submissions.xml", "w") as sf:
                    subprocess.run(
                        ["xctrace", "export", "--input", str(tr_path), "--xpath", '/trace-toc/run[@number="1"]/data/table[@schema="metal-application-command-buffer-submissions"]'],
                        stdout=sf, stderr=subprocess.DEVNULL,
                    )
                # Flush remaining PROBE=4 events by running 1 short request
                subprocess.run(
                    ["python3", "chat_bench.py", model_id, "flush-ev", "--runs", "1", "--prompts", "prose", "--max-tokens", "256"],
                    cwd=str(Path.home() / "infra/bench"),
                    env=bench_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                )
                g_out = subprocess.run(
                    [PY, "-I", str(REPO / "tools/gpu_gaps.py"), str(tr_base), str(EVDIR)],
                    capture_output=True, text=True,
                )
                print(g_out.stdout, flush=True)
                if g_out.stderr:
                    print("  gpu_gaps stderr:", g_out.stderr[:300], flush=True)
                i_out = subprocess.run(
                    [PY, "-I", str(REPO / "tools/gpu_idle.py"), "--cycle-ms", "12.0", str(tr_base) + ".xml"],
                    capture_output=True, text=True,
                )
                print("  gpu_idle:", i_out.stdout.strip(), flush=True)
                shutil.rmtree(tr_path, ignore_errors=True)
                for xml_f in (Path(str(tr_base) + ".xml"), Path(str(tr_base) + "-metal-application-command-buffer-submissions.xml")):
                    if xml_f.exists():
                        xml_f.unlink()

        # Summarize host phase wall & thread-CPU durations per prompt from EVDIR
        import glob
        import numpy as np
        evs = sorted(glob.glob(str(EVDIR / "ev_*.npz")))
        if evs:
            zs = [np.load(f) for f in evs]
            all_c = np.concatenate([x["code"] for x in zs])
            all_t = np.concatenate([x["t"] for x in zs])
            all_u = np.concatenate([x["cpu"] for x in zs])
            pairs_spec = [(2, "cycle"), (4, "verify"), (6, "predraft"), (8, "chain"), (10, "rollback"), (12, "async_eval"), (16, "eval")]
            for p, (w0, w1) in prompt_windows.items():
                # Skip first 1.5s of prompt window (prefill + warmup)
                s0 = w0 + int(1.5e9)
                m_win = (all_t >= s0) & (all_t <= w1)
                c_w, t_w, u_w = all_c[m_win], all_t[m_win], all_u[m_win]
                ncyc = max(int(np.sum(c_w == 1)) - 1, 1)
                print(f"\n=== Host Event Breakdown ({p}, ~{ncyc} steady cycles) ===", flush=True)
                for cin, pname in pairs_spec:
                    w_tot, u_tot, cnt = 0, 0, 0
                    ot, ou = None, None
                    for cc, tt, uu in zip(c_w, t_w, u_w):
                        if cc == cin:
                            ot, ou = tt, uu
                        elif cc == cin + 1 and ot is not None:
                            w_tot += (tt - ot)
                            u_tot += (uu - ou)
                            cnt += 1
                            ot = None
                    print(f"  {pname:<12} calls/cyc={cnt/ncyc:5.2f}  wall={w_tot/1e3/ncyc:7.1f} us/cyc  cpu={u_tot/1e3/ncyc:7.1f} us/cyc", flush=True)

        # Print sanitized MTP / gate lines from side.log
        side_log.flush()
        for line in (OUT / "side.log").read_text(errors="replace").splitlines():
            if "key" in line.lower():
                continue
            if any(k in line for k in ("MTP[", "depth gate", "shortlist", "accept kernel")):
                print("  log:", line, flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
        for p in port_pids(8011):
            try:
                os.kill(p, 15)
            except OSError:
                pass
        side_log.close()


if __name__ == "__main__":
    main()
