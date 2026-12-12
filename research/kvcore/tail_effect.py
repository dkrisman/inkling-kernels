#!/usr/bin/env python3
"""kvcore: what does a decoded tail cost? (harness, loads the model)

A restore that ends at a block boundary inside records gives the cache a tail of decoded records in place of the
exact newest 1,024 rows. This prefills CTX tokens of real text onto packed caches (so the history is records and
the tail exact), copies the state, and in the copy replaces every full-attention visit's exact tail by what its
records would decode to. Both states then read the same next tokens, teacher-forced, and the next-token
distributions are compared by position after the restore point:

  0-255, 256-1,023    the decoded rows are inside the relative-bias band of these positions (first order)
  1,024-2,047         only rows computed next to decoded rows are (second order)
  2,048-2,303         after a 2,048-token re-prefill, which is what follows such a restore when oMLX stored a
                      prompt block-aligned inside the reply (the next turn re-prefills at least one block)

and, for scale: the same comparison between two copies of the exact state (must be zero), and against a control
whose only change is ONE decoded row (the newest row's keys, in one visit). Any change of arithmetic moves this
measure by about the same amount at every later position (near-ties flip and the texts stay teacher-forced), so
the control is the floor that a decoded tail has to be read against.

  source tools/live_env.sh; $OMLX_PY -I research/kvcore/tail_effect.py [--ctx 49152] [--starts 3]
"""
import argparse
import copy
import os
import sys
from pathlib import Path

os.environ["INKLING_KV_FORMAT"] = os.environ.get("INKLING_KV_FORMAT", "fit4")
root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "experiments"), str(root / "tools")]
import mlx.core as mx  # noqa: E402

import decode_bench as db  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=49152, help="tokens before the restore point (a multiple of 2,048, over PACK_MIN)")
ap.add_argument("--starts", type=int, default=3, help="texts (different parts of the corpus)")
a = ap.parse_args()
WINDOWS = [(0, 256), (256, 1024), (1024, 2048), (2048, 2304)]


def stats(la, lb):
    """Per position: total variation of the next-token distributions, and whether the top choice is the same."""
    pa, pb = mx.softmax(la.astype(mx.float32), axis=-1), mx.softmax(lb.astype(mx.float32), axis=-1)
    tv = 0.5 * mx.abs(pa - pb).sum(axis=-1)
    same = (mx.argmax(la, axis=-1) == mx.argmax(lb, axis=-1)).astype(mx.float32)
    mx.eval(tv, same)
    return tv.reshape(-1).tolist(), same.reshape(-1).tolist()


def main():
    from mlx_lm.models.cache import make_prompt_cache

    import kvcore

    model, tok = db.load()
    kernels = os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap,kvpack")
    db.install_kernels(model, kernels if "kvpack" in kernels else kernels + ",kvpack")
    corp = os.path.expanduser("~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/admin/bench_corpora")
    texts = [open(os.path.join(corp, "novel_en.txt"), errors="ignore").read(),
             open(os.path.join(corp, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(corp, "code_python.txt"), errors="ignore").read()]
    need = a.ctx + 2304 + 8
    acc = {w: [[], []] for w in WINDOWS}
    floor = {w: [[], []] for w in WINDOWS}
    zero = []
    for s in range(a.starts):
        text = texts[s % 2]
        ids = tok.encode(text[(s // 2) * 400000:(s // 2) * 400000 + need * 5])[:need]
        assert len(ids) == need, len(ids)
        cache = make_prompt_cache(model)
        for i in range(0, a.ctx, 2048):
            mx.eval(model(mx.array([ids[i:i + 2048]]), cache=cache))
            if (i // 2048) % 8 == 7:
                mx.clear_cache()
        packed = [c for c in cache if type(c) is kvcore.PackedKV and c.packed]
        assert len(packed) == 8, f"{len(packed)} packed caches (is CTX over PACK_MIN?)"
        exact, decoded = copy.deepcopy(cache), copy.deepcopy(cache)
        for c in decoded:
            if type(c) is kvcore.PackedKV and c.packed:
                c.tk[..., :c.T, :] = c.kc.decode(c.kc.encode(c.tk[..., :c.T, :]), c.tk.dtype)
                c.tv[..., :c.T, :] = c.vc.decode(c.vc.encode(c.tv[..., :c.T, :]), c.tv.dtype)
                mx.eval(c.tk, c.tv)
        twin, control = copy.deepcopy(cache), copy.deepcopy(cache)
        c0 = next(c for c in control if type(c) is kvcore.PackedKV and c.packed)
        c0.tk[..., c0.T - 1:c0.T, :] = c0.kc.decode(c0.kc.encode(c0.tk[..., c0.T - 1:c0.T, :]), c0.tk.dtype)    # the newest row: it stays in the tail
        mx.eval(c0.tk)
        la = model(mx.array([ids[a.ctx:a.ctx + 2048]]), cache=exact)
        lb = model(mx.array([ids[a.ctx:a.ctx + 2048]]), cache=decoded)
        lz = model(mx.array([ids[a.ctx:a.ctx + 2048]]), cache=twin)
        lc = model(mx.array([ids[a.ctx:a.ctx + 2048]]), cache=control)
        for (w0, w1) in WINDOWS[:3]:
            tv, same = stats(la[:, w0:w1], lc[:, w0:w1])
            floor[(w0, w1)][0] += tv
            floor[(w0, w1)][1] += same
        for (w0, w1) in WINDOWS[:3]:
            tv, same = stats(la[:, w0:w1], lb[:, w0:w1])
            acc[(w0, w1)][0] += tv
            acc[(w0, w1)][1] += same
        zero += stats(la[:, :256], lz[:, :256])[0]
        del la, lb, lz, lc
        la = model(mx.array([ids[a.ctx + 2048:a.ctx + 2304]]), cache=exact)
        lb = model(mx.array([ids[a.ctx + 2048:a.ctx + 2304]]), cache=decoded)
        lc = model(mx.array([ids[a.ctx + 2048:a.ctx + 2304]]), cache=control)
        tv, same = stats(la, lb)
        acc[WINDOWS[3]][0] += tv
        acc[WINDOWS[3]][1] += same
        tv, same = stats(la, lc)
        floor[WINDOWS[3]][0] += tv
        floor[WINDOWS[3]][1] += same
        del lc
        t = packed[0]
        print(f"text {s}: {a.ctx} tokens prefilled (P {t.P}, T {t.T}); done", flush=True)
        del cache, exact, decoded, twin, control, la, lb
        mx.clear_cache()
    print(f"two copies of the exact state: mean TV {sum(zero) / len(zero):.2e} (must be 0)")
    for w in WINDOWS:
        tv, same = acc[w]
        ftv, fsame = floor[w]
        print(f"positions {w[0]:5d}-{w[1] - 1:5d} after the restore point: decoded tail top-1 agreement {100 * sum(same) / len(same):.2f}%, "
              f"mean TV {sum(tv) / len(tv):.4f}; one decoded row (the floor) {100 * sum(fsame) / len(fsame):.2f}%, {sum(ftv) / len(ftv):.4f} "
              f"({len(tv)} positions)", flush=True)


if __name__ == "__main__":
    main()
