#!/usr/bin/env python3
"""Subtractive profiling: stub out one component at a time and measure decode ms/step.

The output is numerically wrong when a component is stubbed; only the timing
matters. cost(component) ~= baseline - stubbed.

  $OMLX_PY -I tools/ablate.py --remove moe
  components: moe experts route attn attnres loopmix shortconv dynconv lmhead
"""

import argparse
import sys
import time

from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools"]  # -I drops the script dir
import decode_bench as db  # noqa: E402


def stub(name):
    from omlx.patches.inkling2 import kernels, model as M

    if name == "moe":  # routing + experts
        M.Inkling2MoE.__call__ = lambda self, x: x.astype(mx.float32)
    elif name == "experts":  # keep routing, drop gather_qmm/swiglu/sum
        def f(self, x):
            flat = x.reshape(-1, x.shape[-1])
            inds, w = self.route(flat)
            return (x.astype(mx.float32) * w.sum()).reshape(x.shape)
        M.Inkling2MoE.__call__ = f
    elif name == "route":  # fixed experts, no router matmul/topk
        orig = M.Inkling2Experts.__call__
        def f(self, x):
            flat = x.reshape(-1, x.shape[-1])
            inds = mx.broadcast_to(mx.arange(8, dtype=mx.uint32), (flat.shape[0], 8))
            w = mx.full((flat.shape[0], 8), 0.125, mx.float32)
            return orig(self.experts, flat, inds, w).reshape(x.shape)
        M.Inkling2MoE.__call__ = f
    elif name == "attn":
        kernels.banded_sink_attention = lambda q, k, v, rel, sink, **kw: q
    elif name == "attnres":
        M.AttnResQuery.__call__ = lambda self, blocks, pn: mx.broadcast_to(
            pn[:, :, None, :], (*pn.shape[:2], self.query.shape[0], pn.shape[-1]))
    elif name == "loopmix":
        M._mix_messages = lambda x, message, down, gain_forget: x
    elif name == "loopmsg":  # keep the mix but feed it a constant message (drops loop_message attn-res)
        orig_call = M.Inkling2Layer.__call__
        def f(self, h, blocks, cache=None, bank=None, tau=None):
            if bank is not None:
                bank = ([b * 0 for b in bank[0]], bank[1] * 0)
            return orig_call(self, h, blocks, cache=cache, bank=bank, tau=tau)
        M.Inkling2Layer.__call__ = f
    elif name == "shortconv":
        def sc(x, w, state, scale, residual=None, out_dtype=None, dtype=None):
            y = x if residual is None else x.astype(mx.float32) + residual
            if out_dtype is not None:
                y = y.astype(out_dtype)
            elif dtype is not None:
                y = y.astype(dtype)
            return y, mx.concatenate([state, x.astype(state.dtype)], axis=1)
        kernels.short_conv = sc
    elif name == "dynconv":
        def dc(x, taps, static, state, n_kv, scale, out_dtype=None):
            y = x if out_dtype is None else x.astype(out_dtype)
            return y, mx.concatenate([state, x.astype(state.dtype)], axis=1)
        kernels.dynamic_conv = dc
    elif name == "lmhead":
        M.Model.logits_from_hidden = lambda self, h: h[..., :1024]
    else:
        raise SystemExit(f"unknown component {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remove", default="")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--kernels", default="")
    ap.add_argument("--rows", type=int, default=1,
                    help=">1: time N-row MTP verify blocks through oMLX's verify wrapper (sync, median)")
    a = ap.parse_args()
    model, _ = db.load()
    db.install_kernels(model, a.kernels)
    for name in filter(None, a.remove.split(",")):
        stub(name)
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    logits = model(mx.array([[(i * 7919) % 50000 + 100 for i in range(1024)]]), cache=cache)
    y = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
    mx.eval(y)
    if a.rows > 1:
        import statistics as st
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
        toks = [(i * 7919) % 50000 + 100 for i in range(a.rows * (a.steps + 10))]

        def block(s):
            blk = mx.array([toks[a.rows * s:a.rows * (s + 1)]])
            return bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]

        for s in range(10):
            mx.eval(block(s))
        ts = []
        for s in range(10, a.steps + 10):
            t0 = time.perf_counter()
            mx.eval(block(s))
            ts.append(time.perf_counter() - t0)
        print(f"remove={a.remove or 'none':<12} {1000 * st.median(ts):6.2f} ms/{a.rows}-row block")
        return
    step = lambda y: mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)[:, None]
    for _ in range(10):
        y = step(y)
        mx.eval(y)
    t0 = time.perf_counter()
    nxt = step(y)
    mx.async_eval(nxt)
    for _ in range(a.steps):
        y = nxt
        nxt = step(y)
        mx.async_eval(nxt)
        mx.eval(y)
    mx.eval(nxt)
    ms = 1000 * (time.perf_counter() - t0) / (a.steps + 1)
    print(f"remove={a.remove or 'none':<12} {ms:6.2f} ms/step")


if __name__ == "__main__":
    sys.exit(main())
