#!/usr/bin/env python3
"""Wave gamma, question A (Fable): what does verifying B requests' MTP blocks cost?

B sequences, each prefilled with its own text (ctx tokens), then timed R-row verify blocks of
consecutive real tokens through oMLX's verify wrapper, teacher-forced (no rollback), in modes:

  seq     B batch-1 blocks one after another, a sync after each     (time slicing; the copies' work)
  pipe    B batch-1 blocks built, then one sync for all            (one process, graphs pipelined)
  batch   one [B, R] forward on the merged cache                   (what the server's batch path runs today)
  wide    ONE sequence, B*R-row blocks, rows drawn from B texts    (the fast paths' cost at B*R rows with
                                                                   B streams' expert routing; attention is
                                                                   one context, so a timing proxy only)
  wide1   ONE sequence, B*R consecutive rows of one text           (the earlier figure; same-text routing)
  shared  ONE forward of B*R rows on the B private caches (sharedfwd.py)

  python -I tools/fable_bxr.py --b 2 --rows 3 --modes seq,pipe,batch,wide,wide1 --kernels $LIVE_KERNELS
Prints ms per cycle (all B blocks) per mode, median over --steps.
"""

import argparse
import os
import statistics as st
import sys
import time

import mlx.core as mx

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import decode_bench as db  # noqa: E402

TEXTS = ["NOTES.md", "HANDOFF.md", "moe.py", "research/wave-beta/SYNTHESIS.md",
         "research/wave-beta/RESEARCH-CARBON.md", "postmix.py", "research/distill/PLAN.md", "preproj.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=2)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--modes", default="seq,pipe,batch,wide,wide1")
    ap.add_argument("--kernels", default="")
    ap.add_argument("--check", action="store_true", help="thr,seq: compare every block's logits (argmax ids and sum) between the two modes")
    a = ap.parse_args()
    B, R = a.b, a.rows

    model, tok = db.load()
    db.install_kernels(model, a.kernels)
    if os.environ.get("INKLING_EXPERT_PAD"):
        import exppad
        exppad.install()
    if os.environ.get("INKLING_BATCH_KERNELS"):
        import batchkern
        batchkern.install()
    if os.environ.get("INKLING_EXPERT_SPLITK"):  # one pass over each expert's weights, split K
        import expsplit
        expsplit.install()
    if os.environ.get("INKLING_ROWMM_SPLITK"):  # FP32 router / loop-message matmuls with K split
        import rowsplit
        rowsplit.install()
    if os.environ.get("INKLING_PROJ_FUSE"):  # loop-mixed in_proj slices and q/k/v in one 8-bit launch
        import projfuse
        projfuse.install()
    if os.environ.get("FABLE_PAIRS_PER_EXPERT"):   # where oMLX's batched experts leave the per-pair path
        from omlx.patches.inkling2 import verify_experts as VE
        VE.PAIRS_PER_EXPERT = int(os.environ["FABLE_PAIRS_PER_EXPERT"])
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    need = a.ctx + R * (a.steps + 8) * max(1, B)   # wide draws B*R per block from text 0 in wide1
    ids = []
    for b in range(B):                      # past 8 sequences the texts repeat at other offsets
        t = tok.encode(open(os.path.join(HERE, TEXTS[b % len(TEXTS)])).read())
        off = (b // len(TEXTS)) * 997
        while len(t) < need + off:
            t = t + t
        ids.append(t[off:off + need])

    def fresh(text_ids):
        cache = make_prompt_cache(model)
        logits = model(mx.array([text_ids[:a.ctx]]), cache=cache)
        mx.eval(logits, [c.state for c in cache if hasattr(c, "state")])
        return cache

    def verify(blk, cache):
        return bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]

    def settle():
        mx.synchronize()
        mx.clear_cache()

    def timed(name, step):
        for s in range(6):
            step(s)
        ts = []
        for s in range(6, a.steps + 6):
            t0 = time.perf_counter()
            step(s)
            ts.append(time.perf_counter() - t0)
        ms = 1000 * st.median(ts)
        q = sorted(ts)
        print(f"RESULT mode={name} B={B} R={R} ctx={a.ctx}: {ms:.2f} ms/cycle "
              f"(p25 {1000 * q[len(q) // 4]:.2f}, p75 {1000 * q[3 * len(q) // 4]:.2f}; "
              f"{ms / B:.2f} per request)", flush=True)
        settle()

    sig = {}

    def run(mode, i, s, cache):
        out = verify(blk(i, s), cache)
        if not a.check:
            mx.eval(out)
            return
        o = out.astype(mx.float32)
        c = mx.concatenate([o.argmax(-1).reshape(-1).astype(mx.float32), o.sum().reshape(1), o.max().reshape(1)])
        mx.eval(c)
        sig[(mode, i, s)] = c.tolist()

    def blk(i, s):
        return mx.array([ids[i][a.ctx + R * s: a.ctx + R * (s + 1)]])

    for mode in a.modes.split(","):
        if mode == "seq":
            caches = [fresh(t) for t in ids]

            def step(s):
                for i in range(B):
                    run("seq", i, s, caches[i])
            timed(mode, step)
        elif mode == "pipe":
            caches = [fresh(t) for t in ids]

            def step(s):
                outs = [verify(blk(i, s), caches[i]) for i in range(B)]
                mx.eval(outs)
            timed(mode, step)
        elif mode in ("pipe2", "pipe2s"):
            # ONE thread, B MLX streams (B Metal command queues): each request's block is built and
            # submitted on its own stream, then one wait for all. pipe2s: a sync per request after all
            # are submitted (what a cycle's acceptance does).
            caches = [fresh(t) for t in ids]
            streams = [mx.new_stream(mx.gpu) for _ in range(B)]

            def step(s, mode=mode):
                outs = []
                for i in range(B):
                    with mx.stream(streams[i]):
                        o = verify(blk(i, s), caches[i])
                        if a.check:
                            f = o.astype(mx.float32)
                            o = mx.concatenate([f.argmax(-1).reshape(-1).astype(mx.float32), f.sum().reshape(1), f.max().reshape(1)])
                        mx.async_eval(o)
                    outs.append(o)
                if mode == "pipe2s":
                    for o in outs:
                        mx.eval(o)
                else:
                    mx.eval(outs)
                if a.check:
                    for i, o in enumerate(outs):
                        sig[("thr", i, s)] = o.tolist()
            timed(mode, step)
        elif mode == "batch":
            rows = [fresh(t) for t in ids]
            merged = [type(rows[0][j]).merge([rc[j] for rc in rows]) for j in range(len(rows[0]))]
            merged = model.restore_cache(merged) if hasattr(model, "restore_cache") else merged

            def step(s):
                inp = mx.concatenate([blk(i, s) for i in range(B)], axis=0)
                mx.eval(verify(inp, merged))
            timed(mode, step)
        elif mode == "thr":
            # B threads, each with its own MLX GPU stream (its own Metal command queue), each
            # running batch-1 blocks: two copies' GPU sharing with one copy of the weights?
            import threading
            caches = [fresh(t) for t in ids]
            N = a.steps
            warm = threading.Lock()
            start = threading.Barrier(B + 1)
            done = [None] * B
            use_new = os.environ.get("FABLE_THR_STREAM", "new") == "new"

            def work(i):
                try:
                    work1(i)
                except BaseException:
                    import traceback
                    print(f"THREAD {i} FAILED:\n" + traceback.format_exc(), flush=True)
                    start.abort()

            def work1(i):
                # streams are thread-local in this MLX: make (and warm) each in its own thread
                ctx = mx.stream(mx.new_stream(mx.gpu)) if use_new else mx.stream(mx.gpu)
                with ctx:
                    with warm:
                        for s in range(4):
                            run("thr", i, s, caches[i])
                    start.wait(timeout=120)
                    t0 = time.perf_counter()
                    for s in range(4, N + 4):
                        run("thr", i, s, caches[i])
                    done[i] = time.perf_counter() - t0
            th = [threading.Thread(target=work, args=(i,)) for i in range(B)]
            for t in th:
                t.start()
            try:
                start.wait(timeout=120)
            except threading.BrokenBarrierError:
                for t in th:
                    t.join()
                print(f"RESULT mode=thr B={B} R={R}: FAILED (a worker raised; see above)", flush=True)
                continue
            t0 = time.perf_counter()
            for t in th:
                t.join()
            wall = time.perf_counter() - t0
            print(f"RESULT mode=thr B={B} R={R} ctx={a.ctx}: {1000 * wall / N:.2f} ms/cycle wall for all B "
                  f"(per thread {', '.join(f'{1000 * d / N:.2f}' for d in done)} ms/block)", flush=True)
            settle()
        elif mode == "shared":
            # all B blocks in ONE forward on the B private caches (sharedfwd.py)
            import sharedfwd
            caches = [fresh(t) for t in ids]

            def step(s):
                inp = mx.concatenate([blk(i, s) for i in range(B)], axis=0)
                outs = sharedfwd.verify(model, inp, caches)
                mx.eval([o[0] for o in outs])
            timed(mode, step)
            print(f"  sharedfwd visits: {sharedfwd.STATS}", flush=True)
        elif mode in ("wide", "wide1"):
            cache = fresh(ids[0])
            W = B * R

            def step(s, mode=mode):
                if mode == "wide":
                    row = sum((ids[i][a.ctx + R * s: a.ctx + R * (s + 1)] for i in range(B)), [])
                else:
                    row = ids[0][a.ctx + W * s: a.ctx + W * (s + 1)]
                mx.eval(verify(mx.array([row]), cache))
            timed(mode, step)
        else:
            raise SystemExit(f"unknown mode {mode}")
    if a.check:
        keys = [k for k in sig if k[0] == "thr" and ("seq",) + k[1:] in sig]
        same = sum(sig[k] == sig[("seq",) + k[1:]] for k in keys)
        ids_same = sum(sig[k][:-2] == sig[("seq",) + k[1:]][:-2] for k in keys)
        worst = max((abs(sig[k][-2] - sig[("seq",) + k[1:]][-2]) for k in keys), default=0)
        print(f"CHECK thr vs seq: {len(keys)} blocks compared, {same} identical (argmax ids + sum + max), "
              f"{ids_same} with identical argmax ids, worst |sum diff| {worst:.4g}")


if __name__ == "__main__":
    sys.exit(main())
