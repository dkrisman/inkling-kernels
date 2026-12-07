"""Replay each supported second draft from the same captured prefix and count its extra experts."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path.home() / "src/inkling-kernels"
CAP = Path.home() / "src/inkling-research/cap-sfx"
sys.path[:0] = [str(HERE), str(REPO)]
from trace_side import check_free


def select_records(per_request, seed):
    requests = json.loads((CAP / "requests.json").read_text())
    times = np.array([q["t0"] for q in requests])
    assert np.all(np.diff(times) > 0)
    data = [[] for _ in requests]
    histories = {}
    fields = ("x0", "d0", "hlen", "r0", "qent0", "qent1", "qent2", "q1ids", "q1lq", "p1ids", "p1pr")
    for path in sorted(CAP.glob("cap_*.npz")):
        pid = path.stem.split("_")[1]
        with np.load(path) as z:
            arrays = {k: z[k] for k in (*fields, "k", "t", "req")}
        request = np.searchsorted(times, arrays["t"], side="right") - 1
        for i, j in enumerate(request):
            if j < 0 or arrays["t"][i] > requests[j]["t1"] or arrays["k"][i] != 3:
                continue
            hl = int(arrays["hlen"][i])
            if hl < 2:
                continue
            key = (pid, int(arrays["req"][i]))
            if key not in histories:
                hp = CAP / f"hist_{key[0]}_{key[1]}.npy"
                histories[key] = np.load(hp) if hp.is_file() else np.array([])
            row = {k: arrays[k][i] for k in fields}
            data[j].append((key, row))
    rng = np.random.default_rng(seed)
    groups = []
    for j, entries in enumerate(data):
        valid = []
        previous = []
        for key, row in entries:
            h = histories[key]
            anchors = [(int(row["hlen"]) - 1, int(row["x0"]))]
            anchors += previous[-3:]
            if all(0 <= i < len(h) and int(h[i]) == token for i, token in anchors):
                valid.append((key, row))
            previous.append(anchors[0])
        if not valid:
            continue
        indices = sorted(rng.choice(len(valid), size=min(per_request, len(valid)), replace=False).tolist())
        chosen = [valid[i] for i in indices]
        groups.append((j, requests[j]["prompt"], len(valid), chosen))
    return groups, histories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-request", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2811)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit-requests", type=int, default=0)
    args = parser.parse_args()
    check_free()
    groups, histories = select_records(args.per_request, args.seed)
    groups = groups[args.start:args.start + args.limit_requests if args.limit_requests else None]
    args.out.mkdir(exist_ok=True)
    for j, prompt, population, choices in groups:
        if (args.out / f"request-{j:02d}.json").exists():
            raise FileExistsError(f"request {j} already measured")
    import mlx.core as mx
    import decode_bench as db
    import moe
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    mx.disable_compile()  # expose the per-visit router arrays, as tools/route_probe.py does
    mx.set_cache_limit(2 * 1024**3)
    model, _ = db.load()
    db.install_kernels(model, os.environ["LIVE_KERNELS"])
    before = moe.fused_experts
    seen = []

    def collect(experts, x, inds, *args, **kw):
        if tuple(inds.shape) == (3, 8):
            seen.append(inds)
        return before(experts, x, inds, *args, **kw)

    moe.fused_experts = collect

    def branch(cache, anchor, first, candidate):
        seen.clear()
        block = mx.array([[anchor, first, candidate]], dtype=mx.int32)
        logits = bg._call_backbone_captured(model, block, cache, n_confirmed=1, capture_layer_ids=None)[0]
        if len(seen) != 48:
            raise RuntimeError(f"captured {len(seen)} visits; expected 48")
        ids = mx.stack(seen)
        mx.eval(logits, ids)
        routed = np.asarray(ids).astype(np.uint8)
        top = int(mx.argmax(logits[0, 1]).item())
        # keep=accepted+1. Here zero of the three input rows should remain for the next candidate.
        if not model.mtp_partial_rollback(cache, -1, 2):
            raise RuntimeError("full branch rollback failed")
        return routed, top

    for j, prompt, population, choices in groups:
        fout = args.out / f"request-{j:02d}.json"
        cache = None
        prior_key = None
        pos = 0
        outputs = []
        for key, row in choices:
            anchor = int(row["x0"])
            first = int(row["d0"])
            end = int(row["hlen"]) - 1
            if cache is None or key != prior_key or end < pos:
                cache = make_prompt_cache(model)
                pos = 0
            prior_key = key
            history = histories[key]
            while pos < end:
                stop = min(end, pos + 1024)
                mx.eval(model(mx.array(history[pos:stop][None, :]), cache=cache))
                pos = stop
            raw_q = np.exp(row["q1lq"].astype(np.float64))
            valid = (raw_q > 0) & (row["q1ids"] >= 0)
            tokens = row["q1ids"][valid].astype(int)
            q = raw_q[valid]
            if not (0.9999 <= q.sum() <= 1.0001) or len(set(tokens)) != len(tokens):
                raise RuntimeError("invalid draft support")
            q /= q.sum()
            reference, top = branch(cache, anchor, first, int(tokens[0]))
            costs = []
            for i, token in enumerate(tokens):
                route, check_top = (reference, top) if i == 0 else branch(cache, anchor, first, int(token))
                if check_top != top or not np.array_equal(reference[:, :2], route[:, :2]):
                    raise RuntimeError("earlier rows changed across counterfactual candidates")
                old = route[:, :2].reshape(48, 16)
                new = route[:, 2]
                if np.any(np.diff(np.sort(new, axis=-1).astype(int), axis=1) == 0):
                    raise RuntimeError("repeated expert in a token's top eight")
                costs.append(int((~(new[:, :, None] == old[:, None, :]).any(axis=2)).sum()))
            repeated, top2 = branch(cache, anchor, first, int(tokens[0]))
            if top2 != top or not np.array_equal(reference, repeated):
                raise RuntimeError("repeat of first branch changed")
            pids = row["p1ids"].astype(int)
            pv = row["p1pr"].astype(float)
            pt = dict(zip(pids, pv))
            outputs.append(dict(hlen=end+1, ids=tokens.tolist(), q=q.tolist(), extra=costs,
                                a=min(1.0, float(row["r0"])), p=[pt.get(v, 0.) for v in tokens],
                                p_known=[v in pt for v in tokens], p64=float(pv.min()),
                                fresh_top_matches=bool(pt.get(top, -1.) >= pv.max() - 1e-7),
                                h01=float(row["qent0"] + row["qent1"]),
                                h012=float(row["qent0"] + row["qent1"] + row["qent2"])))
        temp = fout.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(request=j, prompt=prompt, population=population, rows=outputs)))
        temp.replace(fout)
        print(f"request={j} {prompt} eligible={population} sampled={len(outputs)} "
              f"branches={sum(len(x['ids']) for x in outputs)} "
              f"target_top_agrees={sum(x['fresh_top_matches'] for x in outputs)} "
              f"active_GB={mx.get_active_memory()/1e9:.1f} peak_GB={mx.get_peak_memory()/1e9:.1f}", flush=True)
        del cache
        seen.clear()
        mx.clear_cache()


if __name__ == "__main__":
    main()
