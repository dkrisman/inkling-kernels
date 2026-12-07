#!/usr/bin/env python3
"""Dependency chain of one MTP verify block (3 rows through oMLX's verify wrapper).

Exports the block's graph to DOT and finds the longest path of dispatching primitives
(views and no-op reshapes cost nothing on the GPU). MLX's concurrent encoder serialises
only dependent kernels, so the chain length, not the dispatch count, prices the block.

  $OMLX_PY -I chain.py [--kernels loopmix,moe,preproj,vattn]
      [--rows 3] [--show 80]

Do not include ``overlap``: its mid-build async_eval would evaluate the first visits.
"""

import argparse
import collections
import os
import re
import sys
import tempfile
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode_bench as db  # noqa: E402

VIEWS = {"Slice", "Squeeze", "Reshape", "Transpose", "ExpandDims", "Flatten", "Unflatten",
         "Broadcast", "Split", "AsStrided", "BroadcastAxes", "Depends", "StopGradient"}


def parse_dot(text):
    """Returns {node: label}, [(src, dst)]."""
    labels = dict(re.findall(r'\s*"?([A-Za-z0-9_]+)"?\s*\[[^\]]*label\s*=\s*"([^"]*)"', text))
    edges = re.findall(r'"?([A-Za-z0-9_]+)"?\s*->\s*"?([A-Za-z0-9_]+)"?', text)
    return labels, edges


def parse_dot_seq(text):
    """MLX reuses array names in DOT output; the file is emitted in topological order, so
    bind each array name to its latest producer while reading. Returns primitive labels
    {id: label} in emission order and primitive->primitive edges."""
    labels, edges, producer = {}, [], {}
    for line in text.splitlines():
        m = re.match(r'\{ (\d+) \[label ="([^"]*)"', line)
        if m:
            labels[m.group(1)] = m.group(2); continue
        m = re.match(r'"?([A-Za-z0-9_]+)"? -> "?([A-Za-z0-9_]+)"?$', line.strip())
        if not m:
            continue
        a_, b_ = m.groups()
        if a_ in labels:          # primitive -> array
            producer[b_] = a_
        elif a_ in producer:      # array -> primitive
            edges.append((producer[a_], b_))
    return labels, edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="loopmix,moe,preproj,vattn")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--show", type=int, default=0, help="print this many nodes of the critical path")
    ap.add_argument("--dot", default=os.path.join(tempfile.gettempdir(), "verify.dot"))
    a = ap.parse_args()
    model, tok = db.load()
    db.install_kernels(model, a.kernels)
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    cache = make_prompt_cache(model)
    text = open(Path(__file__).resolve().parent / "NOTES.md").read()
    toks = tok.encode(text)
    mx.eval(model(mx.array([toks[:1024]]), cache=cache))
    pos = 1024
    for _ in range(4):
        blk = mx.array([toks[pos:pos + a.rows]]); pos += a.rows
        mx.eval(bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0])
    blk = mx.array([toks[pos:pos + a.rows]])
    out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
    state = []
    for c in cache:
        st = getattr(c, "state", None)
        for s in (st if isinstance(st, (list, tuple)) else [st]):
            if isinstance(s, mx.array):
                state.append(s)
    mx.export_to_dot(a.dot, out, *state)
    labels, edges = parse_dot_seq(Path(a.dot).read_text())

    def name(n):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)", labels.get(n, ""))
        return m.group(1) if m else ""

    prims = set(labels)
    succ = collections.defaultdict(list)
    nodes = set(labels)
    for s_, d in edges:
        succ[s_].append(d); nodes.update((s_, d))
    order = list(labels)   # emitted in topological order
    cost = {n: (1 if n in prims and name(n) not in VIEWS else 0) for n in nodes}
    best, prev = {}, {}
    for n in order:
        best.setdefault(n, cost[n])
        for d in succ[n]:
            if best[n] + cost[d] > best.get(d, -1):
                best[d] = best[n] + cost[d]; prev[d] = n
    end = max(best, key=best.get)
    path = [end]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    path.reverse()
    crit = [name(n) for n in path if cost[n]]
    cnt = collections.Counter(name(n) for n in prims if name(n) not in VIEWS)
    print(f"{sum(cnt.values())} dispatching primitives; critical chain {best[end]} "
          f"({best[end] / 48:.1f} per visit)")
    print("on the chain:", collections.Counter(crit).most_common(40))
    print("all:", cnt.most_common(40))
    if a.show:
        print(" -> ".join(crit[:a.show]))


if __name__ == "__main__":
    main()
