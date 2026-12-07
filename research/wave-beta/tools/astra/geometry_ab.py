"""Screen expert-kernel variants in a real verify block, one model process at a time."""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_side import check_free

BASE = Path.home() / "src/inkling-kernels"
LAB = HERE / "kernels"
EXPERTS = HERE / "expert-kernels"
ARMS = {
    "live": (BASE, {}),
    "nsg16": (LAB, {"INKLING_MOE_K2E_MAX_SG": "16"}),
    "nsg8": (LAB, {"INKLING_MOE_K2E_MAX_SG": "8"}),
    "nsg16o4": (LAB, {"INKLING_MOE_K2E_MAX_SG": "16", "INKLING_MOE_K2E_O": "4"}),
    "nsg12": (LAB, {"INKLING_MOE_K2E_MAX_SG": "12"}),
    "k1p8": (EXPERTS, {"INKLING_MOE_PACK_K1": "8"}),
    "k2p8": (EXPERTS, {"INKLING_MOE_PACK_K2": "8"}),
    "both8": (EXPERTS, {"INKLING_MOE_PACK_K1": "8", "INKLING_MOE_PACK_K2": "8"}),
    "both16": (EXPERTS, {"INKLING_MOE_PACK_K1": "16", "INKLING_MOE_PACK_K2": "16"}),
}


def run(repo, env, args, path):
    command = [sys.executable, "-IB", *args]
    with path.open("w") as log:
        subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return path.read_text()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["live", "nsg16", "nsg8", "nsg16o4"])
    parser.add_argument("--unit", action="store_true")
    args = parser.parse_args()
    check_free()
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    kernels = env["LIVE_KERNELS"]
    args.output.mkdir(exist_ok=False)
    if args.unit:
        for name in args.arms:
            repo, extra = ARMS[name]
            if name != "live":
                out = run(repo, env | extra, ["test_k2c.py", "1024", "12"], args.output / f"{name}-unit.log")
                if "PASS" not in out:
                    raise ValueError(f"{name} unit/verify test failed")
                print(f"{name} unit and rollback: PASS", flush=True)
    for round_id in range(1, args.rounds + 1):
        order = args.arms if round_id % 2 else args.arms[::-1]
        for name in order:
            repo, extra = ARMS[name]
            out = run(repo, env | extra,
                      ["decode_bench.py", "--rows", str(args.rows), "--text", "--steps", str(args.steps),
                       "--kernels", kernels], args.output / f"{name}-r{round_id}.log")
            ms = re.search(r"verify wrapper\): ([\d.]+) ms/block", out).group(1)
            print(f"round={round_id} arm={name} rows={args.rows} ms_per_block={ms}", flush=True)


if __name__ == "__main__":
    main()
