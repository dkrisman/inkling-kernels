"""Paired, synchronized three-row verify timing for routing-oracle choices at identical prefixes."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from route_choices import REPO, select_records
from trace_side import check_free


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    check_free()
    groups, histories = select_records(16, 2811)
    groups = groups[args.start:args.start + args.count]
    args.out.mkdir(exist_ok=True)
    sys.path.insert(0, str(REPO))
    import mlx.core as mx
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    mx.set_cache_limit(2 * 1024**3)
    model, _ = db.load()
    db.install_kernels(model, os.environ["LIVE_KERNELS"])
    for j, name, population, records in groups:
        targets = json.loads((args.route_dir / f"request-{j:02d}.json").read_text())["rows"]
        assert len(targets) == len(records)
        path = args.out / f"request-{j:02d}.json"
        if path.exists():
            raise FileExistsError(path)
        rng = np.random.default_rng(9071 + j)
        cache, prior_key, pos = None, None, 0
        results = []
        for (key, row), target in zip(records, targets):
            assert target["hlen"] == int(row["hlen"])
            choices = np.asarray(target["ids"])
            costs = np.asarray(target["extra"]) / 48
            cheapest, priciest = int(np.argmin(costs)), int(np.argmax(costs))
            baseline = int(rng.choice(len(choices), p=target["q"]))
            record = dict(hlen=target["hlen"], band=1.7 < target["h01"] <= 2.8,
                          gain_U=float(costs[baseline] - costs[cheapest]),
                          span_U=float(costs[priciest] - costs[cheapest]), delta_ms=0., span_ms=0.)
            results.append(record)
            if len(choices) == 1:
                continue
            end = target["hlen"] - 1
            if cache is None or key != prior_key or end < pos:
                cache, pos = make_prompt_cache(model), 0
            prior_key = key
            h = histories[key]
            while pos < end:
                stop = min(pos + 1024, end)
                mx.eval(model(mx.array(h[pos:stop][None,:]), cache=cache))
                pos = stop
            arms = list(dict.fromkeys((cheapest, baseline, priciest)))
            rng.shuffle(arms)
            inputs = {i: mx.array([[int(row["x0"]), int(row["d0"]), int(choices[i])]]) for i in arms}
            mx.eval(list(inputs.values()))
            times = {i: [] for i in arms}
            order = arms + arms[::-1] + arms   # first server-width pass warms each arm
            for k, arm in enumerate(order):
                mx.eval([c.state for c in cache])
                t0 = time.perf_counter_ns()
                out = bg._call_backbone_captured(model, inputs[arm], cache, n_confirmed=1, capture_layer_ids=None)[0]
                mx.eval(out)
                elapsed = (time.perf_counter_ns() - t0) / 1e6
                if k >= len(arms):
                    times[arm].append(elapsed)
                if not model.mtp_partial_rollback(cache, -1, 2):
                    raise RuntimeError("branch rollback failed")
            med = {i: np.mean(xs) for i,xs in times.items()}
            record.update(delta_ms=med[baseline]-med[cheapest], span_ms=med[priciest]-med[cheapest],
                          indices=[cheapest,baseline,priciest], times=times)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(request=j,prompt=name,population=population,rows=results)))
        temp.replace(path)
        print(f"{name} request={j} rows={len(results)} "
              f"min-vs-q saving={np.mean([r['delta_ms'] for r in results]):+.3f} ms", flush=True)
        del cache
        mx.clear_cache()


if __name__ == "__main__":
    main()
