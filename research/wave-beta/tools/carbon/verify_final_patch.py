#!/usr/bin/env python3
"""Step 6 Final Patch Verification:
1. Confirm :8011 has no listener and ~/src/inkling-kernels is untouched.
2. Run test_depthgate_unit.py across INKLING_GATE={1,full} x INKLING_GATE_SCORE={ent,lpq}.
3. Run test_depthgate.py (full + INKLING_LAYER0_FUSE=1).
4. Run check_logits.py (--steps 128) with INKLING_LAYER0_FUSE=1 + full LIVE_KERNELS.
5. Run 2-round x 250-step subprocess inmodel_ab (decode_bench.py --rows {3,4} --text) for INKLING_LAYER0_FUSE=1.
"""
import os
import subprocess
import sys
from pathlib import Path

SCRATCH = Path("~/src/inkling-research/wave-beta/carbon-scratch")
REPO = SCRATCH / "repo"
ORIG_REPO = Path("~/src/inkling-kernels")
PY = "~/.local/share/uv/tools/omlx/bin/python"
OUT = SCRATCH / "verify_final_patch.txt"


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


sys.stdout = Tee(OUT)

LIVE_ENV = {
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
}
LIVE_KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def main():
    # 1. Safety checks
    r_port = subprocess.run(["lsof", "-t", "-iTCP:8011", "-sTCP:LISTEN"], capture_output=True, text=True)
    assert not r_port.stdout.strip(), f"Port 8011 still active: {r_port.stdout}"
    r_git = subprocess.run(["git", "-C", str(ORIG_REPO), "status", "--porcelain"], capture_output=True, text=True)
    assert not r_git.stdout.strip(), f"Orig repo dirty: {r_git.stdout}"
    print("Safety checks PASS: :8011 free, ~/src/inkling-kernels clean (ab68831).", flush=True)

    # 2. Unit tests
    for gm in ("1", "full"):
        for sc in ("ent", "lpq"):
            env = os.environ.copy()
            env.update({"INKLING_GATE": gm, "INKLING_GATE_SCORE": sc})
            r = subprocess.run([PY, "-I", str(REPO / "test_depthgate_unit.py")], env=env, capture_output=True, text=True)
            assert r.returncode == 0 and "FAIL" not in r.stdout, f"Unit test failed ({gm}, {sc}): {r.stdout}"
            print(f"test_depthgate_unit.py (GATE={gm}, SCORE={sc}): PASS", flush=True)

    # 3. Model-level test_depthgate.py
    env_dg = os.environ.copy()
    env_dg.update(LIVE_ENV)
    env_dg.update({"INKLING_GATE": "full", "INKLING_LAYER0_FUSE": "1"})
    r_dg = subprocess.run([PY, "-I", str(REPO / "test_depthgate.py"), "1024", "30"], env=env_dg, capture_output=True, text=True)
    print("\n--- test_depthgate.py ---\n" + r_dg.stdout.strip(), flush=True)
    assert r_dg.returncode == 0, r_dg.stderr

    # 4. Teacher-forced check_logits.py (--steps 128)
    env_cl = os.environ.copy()
    env_cl.update(LIVE_ENV)
    env_cl["INKLING_LAYER0_FUSE"] = "1"
    r_cl = subprocess.run([PY, "-I", str(REPO / "check_logits.py"), "--kernels", LIVE_KERNELS, "--steps", "128"],
                          env=env_cl, capture_output=True, text=True)
    print("\n--- check_logits.py (--steps 128, LIVE_KERNELS + INKLING_LAYER0_FUSE=1) ---\n" + r_cl.stdout.strip(), flush=True)
    assert r_cl.returncode == 0, r_cl.stderr

    # 5. Subprocess inmodel_ab (matching tools/inmodel_ab.sh: fresh process per arm, interleaved)
    print("\n--- Subprocess inmodel_ab (2 rounds x 250 steps, real text) ---", flush=True)
    for rows in (4, 3):
        vals = {"live": [], "layer0": []}
        for rnd in (1, 2):
            order = [("live", "0"), ("layer0", "1")] if rnd == 1 else [("layer0", "1"), ("live", "0")]
            for label, l0 in order:
                env_ab = os.environ.copy()
                env_ab.update(LIVE_ENV)
                env_ab["INKLING_LAYER0_FUSE"] = l0
                r_ab = subprocess.run(
                    [PY, "-I", str(REPO / "decode_bench.py"), "--rows", str(rows), "--text", "--steps", "250", "--kernels", LIVE_KERNELS],
                    env=env_ab, capture_output=True, text=True,
                )
                assert r_ab.returncode == 0, r_ab.stderr
                line = [ln for ln in r_ab.stdout.splitlines() if "ms/block" in ln][-1]
                ms = float(line.split(":")[1].strip().split()[0])
                vals[label].append(ms)
                print(f"  rows={rows} r{rnd} {label:<7}: {ms:.3f} ms/block", flush=True)
        m_live = sum(vals["live"]) / 2
        m_l0 = sum(vals["layer0"]) / 2
        print(f"  => rows={rows} mean: live={m_live:.3f} ms, layer0={m_l0:.3f} ms (delta={m_l0 - m_live:+.3f} ms)", flush=True)

    print("\nALL STEP 6 VERIFICATIONS PASSED!", flush=True)


if __name__ == "__main__":
    main()
