#!/usr/bin/env python3
"""Multi-row exactness check for NEON stack:
1. HOST_DIET=1 + PR_BF16=1 vs live: verifies 100% bit-identity on ROWS=2,3,4,8.
2. neon_full (HOST_DIET=1 + OPROJ=1 + PR_BF16=1 + K2E_HALF=4) vs live: verifies KL, top-1,
   and clean ROWS=8 copyk fallback (32 KB TG guard in gated_oproj).
"""
import os, subprocess, sys, tempfile
import numpy as np

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
PY = os.path.expanduser("~/.local/share/uv/tools/omlx/bin/python")
LIVE_KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"
BASE_ENV = {
    "MLX_MAX_OPS_PER_BUFFER": "1000", "MLX_MAX_MB_PER_BUFFER": "4000",
    "INKLING_OVERLAP_EARLY": "1,2",
    "INKLING_ATTNFUSE_ATTN": "omlx", "INKLING_VATTN_ATTN": "omlx",
    "INKLING_MOE_FAST": "1", "INKLING_MOE_DD_FAST": "1", "INKLING_MOE_DD": "x",
    "INKLING_PREPROJ_A2": "1", "INKLING_FULLPROJ_A2": "3",
    "INKLING_MOE_K1N": "1", "INKLING_MOE_K1G": "2",
    "INKLING_GATE": "full",
}


def child(out_path):
    sys.path.insert(0, REPO)
    from pathlib import Path
    import mlx.core as mx
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    model, tok = db.load()
    db.install_kernels(model, LIVE_KERNELS)
    ids = tok.encode((Path(REPO) / "NOTES.md").read_text())
    results = {}
    for rows in (2, 3, 4, 8):
        cache = make_prompt_cache(model)
        mx.eval(model(mx.array([ids[:1024]]), cache=cache))
        pos = 1024
        lps = []
        for b in range(4 if rows < 8 else 2):
            blk = mx.array([ids[pos:pos + rows]])
            res = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=[5, 23, 41, 48])
            lg = res[0][0]
            lp = (lg - mx.logsumexp(lg, axis=-1, keepdims=True)).astype(mx.float32)
            mx.eval(lp, *res[3])
            lps.append(np.array(lp))
            assert model.mtp_partial_rollback(cache, rows - 2, rows - 1)
            pos += rows - 1
        results[f"r{rows}"] = np.concatenate(lps, axis=0)
    np.savez(out_path, **results)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    d = tempfile.mkdtemp(prefix="neon-exact-")
    arms = [
        ("live", {"INKLING_HOST_DIET": "0", "INKLING_POSTMIX_OPROJ": "0", "INKLING_POSTMIX_PR_BF16": "0", "INKLING_MOE_K2E_HALF": "0"}),
        ("diet_pr", {"INKLING_HOST_DIET": "1", "INKLING_POSTMIX_OPROJ": "0", "INKLING_POSTMIX_PR_BF16": "1", "INKLING_MOE_K2E_HALF": "0"}),
        ("neon_full", {"INKLING_HOST_DIET": "1", "INKLING_POSTMIX_OPROJ": "1", "INKLING_POSTMIX_PR_BF16": "1", "INKLING_MOE_K2E_HALF": "4"}),
    ]
    paths = {}
    for name, extra in arms:
        p = os.path.join(d, f"{name}.npz")
        env = dict(os.environ)
        env.update(BASE_ENV)
        env.update(extra)
        r = subprocess.run([PY, "-I", __file__, "--child", p], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL {name}:\n{r.stderr[-2000:]}")
            sys.exit(1)
        paths[name] = p
    ref = np.load(paths["live"])
    for name in ("diet_pr", "neon_full"):
        cur = np.load(paths[name])
        print(f"=== {name} vs live ===")
        for rows in (2, 3, 4, 8):
            k = f"r{rows}"
            a, b = ref[k], cur[k]
            bit_eq = bool(np.array_equal(a, b))
            top1 = float((a.argmax(-1) == b.argmax(-1)).mean())
            ok = np.isfinite(a) & np.isfinite(b)
            pa = np.exp(np.where(ok, a, -1e9))
            kl = np.where(ok, pa * (np.where(ok, a, 0.0) - np.where(ok, b, 0.0)), 0.0).sum(-1)
            max_abs = float(np.where(ok, np.abs(a - b), 0.0).max())
            print(f"  ROWS={rows}: bit_eq={bit_eq} top1={top1*100:.2f}% mean_KL={kl.mean():.3e} max_KL={kl.max():.3e} max_|dlp|={max_abs:.3e}")


if __name__ == "__main__":
    main()
