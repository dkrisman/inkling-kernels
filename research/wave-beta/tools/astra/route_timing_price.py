"""Estimate paired real block time and the time value of safely movable draft mass."""
import argparse
import json
from pathlib import Path
import numpy as np

CHAT = ("code", "prose", "explain", "longctx")
FIXED = (12.09, 11.95, 11.96, 13.02)
GATED = (12.36, 11.71, 11.72, 12.69)


def request_metrics(raw, timed):
    assert raw["request"] == timed["request"] and raw["population"] == timed["population"]
    values = []
    for route, time in zip(raw["rows"], timed["rows"], strict=True):
        assert route["hlen"] == time["hlen"]
        t, span = time["delta_ms"], time["span_ms"]
        band = float(time["band"])
        fraction = 0.
        if "indices" in time:
            smallest, draw, largest = time["indices"]
            # Move only mass that would exceed the maximum accepted contribution at its source.
            cap = route["a"] * (route["p"][draw] if route["p_known"][draw] else route["p64"])
            fraction = max(0., 1. - cap / route["q"][draw]) if draw != smallest else 0.
            assert route["extra"][smallest] <= route["extra"][draw] <= route["extra"][largest]
        values.append((t, span, time["gain_U"], time["span_U"], band*t, fraction*t,
                       band*fraction*t, fraction, float(t > 0), band, float("indices" in time)))
    return np.mean(values, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("routes", type=Path)
    parser.add_argument("timed", type=Path)
    args = parser.parse_args()
    groups = {}
    total = 0
    for f in sorted(args.routes.glob("request-*.json")):
        x = json.loads(f.read_text())
        y = json.loads((args.timed / f.name).read_text())
        groups.setdefault(x["prompt"], []).append((x["population"], request_metrics(x, y)))
        total += len(y["rows"])
    print(f"{total} paired cycles across {sum(map(len,groups.values()))} requests")
    rng = np.random.default_rng(11929)
    point, replicates = [], []
    for name in (*CHAT, "edit"):
        population, values = zip(*groups[name])
        w, v = np.array(population), np.stack(values)
        m = np.average(v, axis=0, weights=w)
        print(f"{name:8s} min vs q {1000*m[0]:6.1f} us, max vs min {1000*m[1]:6.1f} us, "
              f"safely movable vs q {1000*m[5]:6.1f} us, band-only safe {1000*m[6]:6.1f} us")
        if name in CHAT:
            pick = rng.integers(len(w), size=(6000, len(w)))
            point.append(m)
            replicates.append((w[pick,None] * v[pick]).sum(axis=1) / w[pick].sum(axis=1)[:,None])
    point = np.stack(point)[None]
    replicates = np.stack(replicates, axis=1)
    def results(a):
        def gain(col, costs):
            return np.mean(100*a[:,:,col] / (np.array(costs)-a[:,:,col]), axis=1)
        mean = a.mean(axis=1)
        return (1000*mean[:,0], 1000*mean[:,1], mean[:,2], mean[:,3],
                1000*mean[:,1]/mean[:,3], 1000*mean[:,0]/mean[:,2],
                1000*mean[:,5], 1000*mean[:,6], 1000*mean[:,4], mean[:,7],
                gain(0,FIXED), gain(5,FIXED), gain(6,GATED), gain(4,GATED))
    labels = ("q minus minimum, us", "maximum minus minimum, us", "q minus minimum, experts/visit",
              "maximum minus minimum, experts/visit", "span slope, us per expert per visit",
              "q slope, us per expert per visit", "safe transfer fixed two, us",
              "safe transfer in gate band only, us/all cycles", "free transfer in gate band, us/all cycles",
              "safe mass transferred (fraction)", "free fixed two, %", "safe fixed two, %",
              "safe gate band, %", "free gate band, %")
    print("Four chat prompts equal weight, whole-request bootstrap stratified by prompt, 95% intervals")
    for label,p,b in zip(labels, results(point), results(replicates)):
        lo,hi=np.quantile(b,(.025,.975))
        print(f"{label:45s} {p[0]:8.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
