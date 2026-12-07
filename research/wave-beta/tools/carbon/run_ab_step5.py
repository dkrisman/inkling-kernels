#!/usr/bin/env python3
"""Step 5: Interleaved Side-Server (:8011) Chat A/B Benchmark (3 rounds x 2 runs, 4 prompts).
Uses carbon-scratch/repo/omlx_hook on 127.0.0.1:8011 ONLY. Never touches :8000 or ~/.omlx.
Filters any 'key' lines from all outputs. Kills :8011 cleanly on exit.

Arms:
  1. base       : exact production live_env.sh
  2. host_l0    : INKLING_OVERLAP_EARLY=2 + INKLING_LAYER0_FUSE=1 + INKLING_GATE_NOPAD_LOGITS=1
  3. full_combo : host_l0 + INKLING_GATE_SCORE=lpq (HMAX=2.6, H3MAX=1.6)
"""
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRATCH = Path("~/src/inkling-research/wave-beta/carbon-scratch")
REPO = SCRATCH / "repo"
AB_DIR = SCRATCH / "ab-step5"
LOG_FILE = SCRATCH / "ab_step5_summary.txt"
PY = "~/.local/share/uv/tools/omlx/bin/python"
MODEL_ID = "mlx-community--Inkling-2-Mini-oQ4e-mtp"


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


def ensure_8011_free():
    pids = port_pids(8011)
    for p in pids:
        try:
            os.kill(p, 15)
        except OSError:
            pass
    t0 = time.time()
    while port_pids(8011) and time.time() - t0 < 15:
        time.sleep(0.5)
    for p in port_pids(8011):
        try:
            os.kill(p, 9)
        except OSError:
            pass
        time.sleep(0.5)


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


def base_env():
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
    })
    return env


def run_arm(name, extra_env, rnd, runs=2):
    label = f"{name}-r{rnd}"
    ensure_8011_free()
    env = base_env()
    env.update(extra_env)

    side_path = AB_DIR / f"side-{label}.log"
    res_path = AB_DIR / f"res-{label}.txt"

    side_f = open(side_path, "w")
    srv = subprocess.Popen(
        [
            str(Path.home() / ".local/bin/omlx"),
            "serve", "--host", "127.0.0.1", "--port", "8011",
            "--model-dir", str(Path.home() / "models"), "--memory-guard-gb", "470",
        ],
        env=env,
        stdout=side_f,
        stderr=subprocess.STDOUT,
    )
    try:
        if not wait_health():
            print(f"ERROR: {label} failed health check!", flush=True)
            return
        bench_env = os.environ.copy()
        bench_env["OMLX_URL"] = "http://127.0.0.1:8011"
        r = subprocess.run(
            ["python3", "chat_bench.py", MODEL_ID, label, "--runs", str(runs)],
            cwd=str(Path.home() / "infra/bench"),
            env=bench_env,
            capture_output=True,
            text=True,
            timeout=1200,
        )
        lines = [ln for ln in r.stdout.splitlines() if "key" not in ln.lower() and label in ln]
        res_path.write_text("\n".join(lines) + "\n")

        # Parse per-prompt tok/s
        by_p = {}
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 8:
                try:
                    tps = float(parts[7])
                    if tps > 0:
                        by_p.setdefault(parts[1], []).append(tps)
                except ValueError:
                    pass
        summary_parts = [f"{k} {sum(v)/len(v):.1f}" for k, v in by_p.items()]
        all_v = [x for v in by_p.values() for x in v]
        mean_tps = sum(all_v) / len(all_v) if all_v else 0.0
        print(f"  {label:<16}: {'  '.join(summary_parts)}  | mean {mean_tps:.2f} tok/s", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
        ensure_8011_free()
        side_f.close()
        # Scrub any accidental key lines from side log just in case
        txt = side_path.read_text(errors="replace")
        clean_txt = "\n".join(ln for ln in txt.splitlines() if "key" not in ln.lower()) + "\n"
        side_path.write_text(clean_txt)


def main():
    existing = port_pids(8011)
    if existing:
        print(f"ERROR: port 8011 already in use by {existing}; aborting!", flush=True)
        sys.exit(1)

    if AB_DIR.exists():
        shutil.rmtree(AB_DIR)
    AB_DIR.mkdir(parents=True, exist_ok=True)

    arms = [
        ("base", {}),
        ("host_l0", {
            "INKLING_OVERLAP_EARLY": "2",
            "INKLING_LAYER0_FUSE": "1",
        }),
        ("full_combo", {
            "INKLING_OVERLAP_EARLY": "2",
            "INKLING_LAYER0_FUSE": "1",
            "INKLING_GATE_SCORE": "lpq",
            "INKLING_GATE_HMAX": "2.6",
            "INKLING_GATE_H3MAX": "1.6",
        }),
    ]

    rounds = 3
    print(f"=== Running {rounds} interleaved rounds x 2 runs across {len(arms)} arms on :8011 ===", flush=True)
    for rnd in range(1, rounds + 1):
        order = arms if rnd % 2 == 1 else list(reversed(arms))
        print(f"\n--- Round {rnd}/{rounds} ({', '.join(a[0] for a in order)}) ---", flush=True)
        for name, eenv in order:
            run_arm(name, eenv, rnd, runs=2)

    print("\n=== ab_analyze.py Summary ===", flush=True)
    an = subprocess.run([PY, "-I", str(REPO / "tools/ab_analyze.py"), str(AB_DIR), "base"], capture_output=True, text=True)
    print(an.stdout, flush=True)
    if an.stderr:
        print("ab_analyze stderr:", an.stderr, flush=True)


if __name__ == "__main__":
    main()
