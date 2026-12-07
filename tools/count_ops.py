#!/usr/bin/env python3
"""Count the primitives (~= GPU dispatches) in one decode step's graph.

  $OMLX_PY -I tools/count_ops.py [--kernels loopmix,attn]
"""

import argparse
import collections
import os
import re
import sys
import tempfile
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools"]
import decode_bench as db  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    model, _ = db.load()
    db.install_kernels(model, a.kernels)
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    logits = model(mx.array([[(i * 7919) % 50000 + 100 for i in range(1024)]]), cache=cache)
    y = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
    mx.eval(y)
    for _ in range(3):  # warm the compiled traces
        y = mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)[:, None]
        mx.eval(y)
    out = mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)
    # everything this step will evaluate: the token plus the cache state it updates
    state = [s for c in cache for s in (c.state if isinstance(c.state, (list, tuple)) else [c.state])
             if isinstance(s, mx.array)]
    path = os.path.join(tempfile.gettempdir(), "step.dot")
    mx.export_to_dot(path, out, *state)
    labels = re.findall(r'label\s*=\s*"([^"]+)"', Path(path).read_text())
    # primitive nodes are drawn as boxes with a primitive name; array nodes carry shapes/ids
    prims = [l for l in labels if re.match(r"^[A-Z][A-Za-z0-9_]*", l) and not re.match(r"^[0-9]", l)]
    cnt = collections.Counter(re.match(r"^[A-Za-z0-9_]+", l).group(0) for l in prims)
    total = sum(cnt.values())
    views = {"Slice", "Squeeze", "Reshape", "Transpose", "ExpandDims", "Flatten", "Unflatten",
             "Broadcast", "Split", "AsStrided", "BroadcastAxes", "Copy"}
    disp = sum(n for k, n in cnt.items() if k not in views)
    print(f"{total} primitive nodes in one decode step ({total / 48:.1f} per layer visit); "
          f"{disp} non-view ({disp / 48:.1f} per visit)")
    for name, n in cnt.most_common(a.top):
        print(f"{n:6d}  {name}")


if __name__ == "__main__":
    main()
