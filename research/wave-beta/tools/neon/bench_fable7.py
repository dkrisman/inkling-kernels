#!/usr/bin/env python3
"""Price Fable 7 (shorter DSpark draft block: block_size 8 -> 4) in both GPU time and proposal quality.
Measures:
1. Synced predraft latency (draft_bench Cycler with live INKLING_DRAFT + shortlist) at block_size=8 vs block_size=4.
2. Expected acceptance overlap E[sum min(p, q)] on 30 real cycles (block_size=8 vs block_size=4)
   against target logits so we see if bidirectional attention to masks 4..7 helps or hurts masks 1..3!
"""
import os, statistics as st, sys, time, types
from pathlib import Path
import numpy as np
import mlx.core as mx

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db
import draft_bench as drb
import draftshort


def bench_block(bs, n_cycles=60):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.utils.sampling import make_sampler
    from omlx.patches.inkling2.dspark import load_inkling2_dspark_model, wrap_inkling2_dspark
    from omlx.speculative.dflash import selection

    model, tok = db.load()
    db.install_kernels(model, os.environ["LIVE_KERNELS"])
    drb.activate_draft("fuse,head4,fold8,layers4")
    draftshort.activate(os.path.expanduser("~/src/inkling-kernels/data/draft-shortlist-32768.npy"))

    dm = load_inkling2_dspark_model(db.MODEL)
    # Apply custom dspark weights if set
    wpath = os.path.expanduser("~/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors")
    if os.path.exists(wpath):
        import draftw
        # Just load weights directly if present? Let's use draftw's path via load_inkling2_dspark_drafter!
    dm.config.block_size = bs
    dm.bind(model)
    drafter = wrap_inkling2_dspark(dm, db.MODEL, depth=2, fixed=True)
    # Re-apply draftfuse/draftq/draftshort wrappers cleanly via load_inkling2_dspark_drafter?
    # Better: just monkeypatch config.block_size before wrap! Wait: let's check what draftw/draftfuse hook.
    return model, drafter, tok, bg, make_sampler, make_prompt_cache, selection


def main():
    import subprocess
    if len(sys.argv) == 2 and sys.argv[1].startswith("--bs="):
        bs = int(sys.argv[1].split("=")[1])
        os.environ["INKLING_DRAFT"] = "fuse,head4,fold8,layers4"
        os.environ["INKLING_DRAFT_SHORTLIST"] = os.path.expanduser("~/src/inkling-kernels/data/draft-shortlist-32768.npy")
        os.environ["INKLING_DSPARK_WEIGHTS"] = f"Inkling-2-Mini={os.path.expanduser('~/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors')}"
        import draftw
        draftw.activate()
        from omlx.patches.inkling2 import dspark
        orig_from = dspark.Inkling2DSparkConfig.from_target_config
        def patched_from(cls, config):
            cfg = orig_from(config)
            cfg.block_size = bs
            return cfg
        dspark.Inkling2DSparkConfig.from_target_config = classmethod(patched_from)

        model, drafter, state, cache, bg = drb.setup(os.environ["LIVE_KERNELS"], "fuse,head4,fold8,layers4", temp=1.0)
        drafter.depth = 3
        state.depth = 3
        draftshort.activate(os.environ["INKLING_DRAFT_SHORTLIST"])
        # Measure 3-draft predraft (as live depthgate full runs!)
        cy = drb.Cycler(model, drafter, state, cache, bg)
        # Override predraft count=3 (live gate=full drafts 3 tokens)
        from omlx.speculative.dflash import selection
        builds, totals, lps_pos0 = [], [], []
        for i in range(50):
            cap = cy.verify()
            mx.random.seed(1000 + i)
            count = mx.array([3], dtype=mx.int32)
            anchor = mx.array([cy.anchor], dtype=mx.int32)
            t0 = time.perf_counter()
            ok = drafter.predraft(drb.GEN_BATCH, state, cap, count, anchor)
            t1 = time.perf_counter()
            assert ok
            pre = drafter._predraft
            tokens, accept = pre.proposals[0]
            out = list(tokens[:3]) + selection.q_arrays(accept[:3])
            mx.eval(out)
            t2 = time.perf_counter()
            if i >= 10:
                builds.append((t1 - t0) * 1e3)
                totals.append((t2 - t0) * 1e3)
                # Save sparse q of pos 0 for distribution shift check
                lps_pos0.append((np.array(accept._ids[0]), np.array(accept._logq[0]),
                                 np.array(accept._ids[1]), np.array(accept._logq[1]),
                                 np.array(accept._ids[2]), np.array(accept._logq[2])))
            drafter.adopt_predraft(state, 2)
            mx.eval(state.drafts)
        np.save(f"/tmp/fable7_bs{bs}.npy", np.array(lps_pos0, dtype=object))
        print(f"block_size={bs} (3 drafts, live draftq+shortlist): host_build={st.median(builds):.3f} ms, synced_total={st.median(totals):.3f} ms (iqr {np.percentile(totals,75)-np.percentile(totals,25):.3f} ms)")
        return

    PY = os.path.expanduser("~/.local/share/uv/tools/omlx/bin/python")
    for bs in (8, 4):
        r = subprocess.run([PY, "-I", __file__, f"--bs={bs}"], text=True)
        assert r.returncode == 0
    a8 = np.load("/tmp/fable7_bs8.npy", allow_pickle=True)
    a4 = np.load("/tmp/fable7_bs4.npy", allow_pickle=True)
    for pos in range(3):
        tvs, top1 = [], []
        for i in range(len(a8)):
            id8, lq8 = a8[i][2 * pos], a8[i][2 * pos + 1]
            id4, lq4 = a4[i][2 * pos], a4[i][2 * pos + 1]
            d8 = {int(k): float(np.exp(v)) for k, v in zip(id8, lq8) if np.isfinite(v)}
            d4 = {int(k): float(np.exp(v)) for k, v in zip(id4, lq4) if np.isfinite(v)}
            top1.append(max(d8, key=d8.get) == max(d4, key=d4.get))
            keys = set(d8) | set(d4)
            tvs.append(0.5 * sum(abs(d8.get(k, 0.0) - d4.get(k, 0.0)) for k in keys))
        print(f"pos {pos} shift (bs=8 vs bs=4): mean TV={np.mean(tvs):.4f}, top-1 agree={np.mean(top1)*100:.1f}%")


if __name__ == "__main__":
    main()
