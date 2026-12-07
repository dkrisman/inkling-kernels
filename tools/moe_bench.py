#!/usr/bin/env python3
"""Expert-kernel microbenchmark at real MTP-verify routing.

1. Greedy-decode a real prompt, then replay it as 3-token verify blocks (the shape MTP
   depth 2 produces) and record every MoE visit's routing (inds, weights, input rows).
2. Report how many distinct experts a block touches per visit (bytes scale with it).
3. Time a chain of 48 visits of the expert kernels on the recorded routing, rows=1 and
   rows=3, and report us/visit and GB/s on the distinct bytes.

  $OMLX_PY -I tools/moe_bench.py [--chain] [--rows 3] \
      [--impl fused,stock,glue,qmv24,fused:k1,fused_experts_w@dedup=0+lpr=4,fused_experts_s@p1=9+tg1=288]

--chain makes each visit's input depend on the previous visit's output (as in the model);
without it the 48 visits are independent and overlap on the GPU (throughput, not latency).
Timings are marginal (1 vs 4 repeats per eval) to exclude the per-eval overhead.
"glue" is the chain's own dependency op; "qmvN" is a dense 8-bit MLX qmv reference of ~N MB.
"""

import argparse
import statistics as st
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools"]
import decode_bench as db  # noqa: E402
import moe  # noqa: E402
import moe_wide  # noqa: E402
import moe_fused  # noqa: E402

PROMPT = (
    "Explain, step by step, how a hash map handles collisions, then write a short Python "
    "function that counts word frequencies in a text file and prints the ten most common words."
)


def expert_bytes(experts) -> int:
    """Bytes of one expert (w13 + w2, weights + scales)."""
    n = 0
    for p in (experts.w13, experts.w2):
        for a in (p.weight, p.scales, getattr(p, "biases", None)):
            if isinstance(a, mx.array) and a.ndim >= 2:
                n += a.nbytes // a.shape[0]
    return n


def record(model, tok, rows, steps):
    """Return a list of blocks; each block is a list of (layer_idx, x, inds, w) per MoE visit."""
    from omlx.patches.inkling2 import model as M
    from mlx_lm.models.cache import make_prompt_cache

    ids = tok.encode(PROMPT)
    cache = make_prompt_cache(model)
    logits = model(mx.array([ids]), cache=cache)
    y = mx.argmax(logits[:, -1, :], axis=-1)
    gen = [y.item()]
    for _ in range(steps * rows + rows):
        y = mx.argmax(model(y[:, None], cache=cache)[:, -1, :], axis=-1)
        gen.append(y.item())

    # replay the continuation as blocks of `rows` tokens on a fresh cache
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([ids]), cache=cache))
    log = []
    orig = M.Inkling2MoE.__call__

    def spy(self, x):
        flat = x.reshape(-1, x.shape[-1])
        inds, w = self.route(flat)
        mx.eval(flat, inds, w)
        log.append((self, flat, inds.astype(mx.uint32), w.astype(mx.float32)))
        return orig(self, x)

    blocks = []
    M.Inkling2MoE.__call__ = spy
    mx.disable_compile()  # the layer stages are mx.compile'd; the spy evaluates inside them
    try:
        for s in range(steps):
            log.clear()
            blk = mx.array([gen[s * rows:(s + 1) * rows]])
            mx.eval(model(blk, cache=cache))
            blocks.append(list(log))
    finally:
        M.Inkling2MoE.__call__ = orig
        mx.enable_compile()
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--impl", default="fused", help="fused | stock | comma list of moe.py functions")
    ap.add_argument("--kernels", default="loopmix,moe,preproj")
    ap.add_argument("--chain", action="store_true",
                    help="serial visits: each visit's input depends on the previous output (like the model)")
    a = ap.parse_args()

    model, tok = db.load()
    db.install_kernels(model, a.kernels)
    blocks = record(model, tok, a.rows, a.steps)
    nvis = len(blocks[0])
    eb = {id(v[0]): expert_bytes(v[0].experts) for v in blocks[0]}
    uniq = [len(set(v[2].reshape(-1).tolist())) for b in blocks for v in b]
    print(f"{len(blocks)} blocks x {nvis} MoE visits, rows={a.rows}: distinct experts per visit "
          f"mean {st.mean(uniq):.1f} (min {min(uniq)}, max {max(uniq)}; {8 * a.rows} if no overlap)")

    glue = mx.compile(lambda x, out: x + (out.reshape(out.shape[0], -1)[:x.shape[0], :1] * 0).astype(x.dtype))

    carry = {}

    def serial(f, vis):
        prev = carry.get("prev")          # continues across repeats within one eval
        outs = []
        for (m, x, i, w) in vis:
            xin = x if prev is None else glue(x, prev)
            prev = f(m, xin, i, w)
            outs.append(prev)
        carry["prev"] = prev
        return outs

    def chain(impl, rows):
        fns = []
        for b in blocks[:4]:
            vis = [(m, x[:rows], i[:rows], w[:rows]) for (m, x, i, w) in b]
            if impl == "glue":
                fns.append(lambda vis=vis: serial(lambda m, x, i, w: x, vis))
            elif impl.startswith("qmv"):              # dense 8-bit qmv reference: qmv<MB>
                mb = int(impl[3:] or 24)
                n_out = mb * 1024 * 1024 // 2304 // 1 // 64 * 64
                ws = [mx.quantize(mx.random.normal((n_out, 2304)).astype(mx.bfloat16) * 0.02, group_size=64, bits=8)
                      for _ in range(48)]
                mx.eval(ws)
                import itertools
                cyc = itertools.cycle(range(48))
                g = lambda m, x, i, w, ws=ws, cyc=cyc: mx.quantized_matmul(x, *ws[next(cyc)], transpose=True,
                                                                group_size=64, bits=8)
                fns.append(lambda vis=vis, g=g: serial(g, vis))
            elif impl == "stock":
                g = lambda m, x, i, w: m.experts(x, i, w)
                fns.append((lambda vis=vis, g=g: serial(g, vis)) if a.chain else
                           (lambda vis=vis: [m.experts(x, i, w) for (m, x, i, w) in vis]))
            else:
                spec, _, extra = impl.partition("@")      # name[:stage][@key=int,...]
                name, _, stage = spec.partition(":")
                name = {"fused_experts_v1": "fused_experts", "fused": "fused_experts"}.get(name, name)
                f = getattr(moe, name, None) or getattr(moe_wide, name, None) or getattr(moe_fused, name)
                kw = {"stage": stage} if stage else {}
                kw.update({k: int(v) for k, v in (kv.split("=") for kv in filter(None, extra.split("+")))})
                if a.chain:
                    g = lambda m, x, i, w, f=f, kw=kw: f(m.experts, x, i, w, **kw)
                    fns.append(lambda vis=vis, g=g: serial(g, vis))
                else:
                    fns.append(lambda vis=vis, f=f, kw=kw: [f(m.experts, x, i, w, **kw) for (m, x, i, w) in vis])
        return fns

    def per_visit(fns, reps):
        """Median seconds per eval of `reps` copies of each block's 48 visits."""
        def run(f):
            carry.clear()
            return [f() for _ in range(reps)]
        calls = [lambda f=f: run(f) for f in fns]
        for c in calls:
            mx.eval(c())
        ts = []
        for _ in range(a.iters):
            for c in calls:
                t = time.perf_counter()
                mx.eval(c())
                ts.append(time.perf_counter() - t)
        return st.median(ts)

    for impl in a.impl.split(","):
        impl = "fused_experts" if impl == "fused" else impl
        for rows in sorted({1, a.rows}):
            fns = chain(impl, rows)
            t1, t4 = per_visit(fns, 1), per_visit(fns, 4)
            us = 1e6 * (t4 - t1) / (3 * nvis)          # marginal: excludes the per-eval overhead
            byt = st.mean(
                sum(eb[id(m)] * len(set(i[:rows].reshape(-1).tolist())) for (m, _, i, _) in b)
                for b in blocks[:4]) / nvis
            print(f"{impl:>24} rows={rows}: {us:6.1f} us/visit (marginal; {1e6 * t1 / nvis:5.1f} incl. eval), "
                  f"{byt / 1e6:5.1f} MB distinct -> {byt / us / 1e3:5.0f} GB/s")


if __name__ == "__main__":
    main()
