"""Untraced A/B for DSpark input length. Only local chat requests go to the owned side process."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_side import MODEL, URL, chat_bench, check_free


def run_arm(bench, prompts, dest, arm, round_id, runs, *, repo=None, switches=None, validate=None,
            edit_runs=0):
    check_free()
    tag = f"{arm}-r{round_id}"
    path = dest / f"side-{tag}.log"
    env = dict(os.environ, INKLING_KERNELS=os.environ["LIVE_KERNELS"], HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str((repo or HERE / "draft-kernels") / "omlx_hook"))
    env.pop("INKLING_PROBE", None)
    env.pop("INKLING_DRAFT_BLOCK", None)
    if switches is not None:
        env.update(switches)
    elif arm != "base":
        env["INKLING_DRAFT_BLOCK"] = arm.removeprefix("block")
    cmd = [str(Path(sys.executable).parent / "omlx"), "serve", "--host", "127.0.0.1", "--port", "8011",
           "--model-dir", str(Path.home() / "models"), "--memory-guard-gb", "470"]
    with path.open("x") as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(90):
                if server.poll() is not None:
                    raise RuntimeError(f"server exited with {server.returncode}")
                try:
                    with urllib.request.urlopen(URL + "/health", timeout=1) as health:
                        if health.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("side server failed to become ready")
            listener = subprocess.check_output(["lsof", "-t", "-iTCP:8011", "-sTCP:LISTEN"], text=True)
            if listener.strip() != str(server.pid):
                raise RuntimeError("side server does not own the listener")
            bench.run(MODEL, "Say hi.", 32)
            log_text = path.read_text()
            if validate is not None:
                validate(log_text, arm)
            elif ("DSpark proposal input uses" in log_text) != (arm != "base"):
                raise RuntimeError(f"wrong draft path for {tag}")
            if "depth gate active (full" not in log_text:
                raise RuntimeError("depth gate not active")
            print(f"{tag} warmed", flush=True)
            with (dest / f"res-{tag}.txt").open("x") as table:
                for name, prompt in prompts.items():
                    for i in range(edit_runs if name == "edit" else runs):
                        res = bench.run(MODEL, prompt, 4096 if name == "edit" else 1024)
                        print(tag, name, i, res["prompt_tokens"], res["completion_tokens"], res["ttft_s"],
                              res["prefill_tps"], res["decode_tps"], file=table, flush=True)
            print(f"{tag} finished", flush=True)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--block", type=int, choices=(4, 5, 6, 7), default=4)
    args = parser.parse_args()
    bench = chat_bench()
    prompts = dict(bench.PROMPTS, longctx=bench.long_context_prompt())
    args.out.mkdir(exist_ok=False)
    arms = [f"block{args.block}", "base"]
    for round_id in range(1, args.rounds + 1):
        for arm in (arms if round_id % 2 else arms[::-1]):
            run_arm(bench, prompts, args.out, arm, round_id, args.runs)


if __name__ == "__main__":
    main()
