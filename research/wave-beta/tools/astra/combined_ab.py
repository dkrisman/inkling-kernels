"""Compare the two published patches together with live and the NEON patch alone."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from draft_ab import chat_bench, run_arm

NEON = dict(INKLING_POSTMIX_OPROJ="1", INKLING_POSTMIX_PR_BF16="1",
            INKLING_HOST_DIET="1", INKLING_MOE_K2E_HALF="4")
OFF = dict.fromkeys(NEON, "0")
ORDERS = (("base", "neon", "both"), ("both", "neon", "base"),
          ("neon", "base", "both"), ("both", "base", "neon"))


def validate(log, arm):
    settings = "0 0 0 0" if arm == "base" else "1 1 1 4"
    if f"astra verify settings {settings}" not in log:
        raise RuntimeError(f"verify patch activation failed for {arm}")
    if ("two-stage LM head on 2-4 row verify blocks" in log) != (arm == "both"):
        raise RuntimeError(f"head activation failed for {arm}")
    if arm == "both" and "head2 screens with the drafter's 4-bit head copy" not in log:
        raise RuntimeError("head screen did not execute on warm-up")
    if arm == "shadow" and "fable shadow: active (exact,4096)" not in log:
        raise RuntimeError("head shadow did not initialize")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--shadow", action="store_true")
    mode.add_argument("--edit-only", action="store_true")
    args = p.parse_args()
    dest = args.out.resolve()
    dest.mkdir(exist_ok=False)
    bench = chat_bench()
    prompts = dict(bench.PROMPTS, longctx=bench.long_context_prompt(), edit=bench.edit_prompt())
    orders = (("shadow",),) if args.shadow else ORDERS
    if args.edit_only:
        prompts = {"edit": prompts["edit"]}
        orders = (("base","both"), ("both","base"), ("both","base"), ("base","both"))
    for round_id, order in enumerate(orders, 1):
        for arm in order:
            repo = (Path.home() / "src/inkling-kernels") if arm == "base" else HERE / "combined-kernels"
            switches = dict(OFF if arm == "base" else NEON, ASTRA_TEST_REPO=str(repo),
                            PYTHONPATH=str(HERE / "combined-hook"),
                            INKLING_HEAD2="4096" if arm == "both" else "0")
            if args.shadow:
                switches.update(FABLE_SHADOW="exact,4096", FABLE_SHADOW_OUT=str(dest / "cycles.jsonl"))
            run_arm(bench, prompts, dest, arm, round_id, 1 if args.shadow else 2,
                    repo=repo, switches=switches, validate=validate, edit_runs=2 if args.edit_only else 1)


if __name__ == "__main__":
    main()
