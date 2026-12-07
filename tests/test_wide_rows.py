#!/usr/bin/env python3
"""Wide verify blocks: the wide-row switches against the 4-row chunks they replace, bit for bit.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_wide_rows.py [ctx_tokens] [blocks]

The compiled layer stages keep one trace per shape, so each arm runs in its own process (a child of this
one): "off" with every wide switch at its default, "on" with
  INKLING_PREPROJ_A2_WIDE (kernel A2 on 5-8-row chunks, sliding and full attention),
  INKLING_LOOPMIX_WIDE (loop controllers, one threadgroup per RT rows),
  INKLING_OPROJ_WIDE (gate + o_proj up to INKLING_OPROJ_WIDE_MAX rows).
Each arm runs, from a fresh cache at ctx_tokens of NOTES.md, `blocks` verify blocks of 6, 8, 12 and 16 rows of
real text (all rows accepted), then 4 single-row decode steps (which read every visit's keys and conv
state). Compared: the logits of every block row, the drafter taps and the decode steps.

Expected: identical everywhere for the A2 and loop-controller switches, except where an "off" block ran a 1-2-row remainder chunk of a full-attention
visit on kernel A (INKLING_FULLPROJ_A2=3), which "on" runs on kernel A2 (6 rows: 4 + 2 -> 6); kernel A2 is not
bit-identical to kernel A (rare one-ulp flips), so those rows may differ and are reported, not failed.
The o_proj switch replaces oMLX's stock o_proj at 6-10 rows with this repository's kernel (per row the same bits
as the live <=5-row kernel, test_oproj_wide.py; not stock's), so with TEST_ON including "op" those widths differ
by design: run TEST_ON=a2,lm for the bit-identity check.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROWS = [int(r) for r in os.environ.get("TEST_ROWS", "6,8,12,16").split(",") if r]
ON = {"INKLING_PREPROJ_A2_WIDE": os.environ.get("TEST_A2_WIDE", "8"),
      "INKLING_LOOPMIX_WIDE": os.environ.get("TEST_LM_WIDE", "8"),
      "INKLING_OPROJ_WIDE": "1", "INKLING_OPROJ_WIDE_MAX": "10"}
_PICK = {"a2": ["INKLING_PREPROJ_A2_WIDE"], "lm": ["INKLING_LOOPMIX_WIDE"],
         "op": ["INKLING_OPROJ_WIDE", "INKLING_OPROJ_WIDE_MAX"]}
_SEL = [k for p in os.environ.get("TEST_ON", "a2,lm").split(",") if p for k in _PICK[p]]   # a subset of the switches
ON = {k: v for k, v in ON.items() if k in _SEL}
OFF = {k: "" for k in ON}
TAPS = [5, 23, 41, 48]


def child(out, n_ctx, n_blocks):
    import mlx.core as mx
    import numpy as np
    sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    kernels = os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
    model, tok = db.load()
    db.install_kernels(model, kernels)
    ids = tok.encode((HERE / "NOTES.md").read_text())
    arrays = {}
    for rows in ROWS:
        cache = make_prompt_cache(model)
        mx.eval(model(mx.array([ids[:n_ctx]]), cache=cache))
        pos = n_ctx
        for i in range(n_blocks):
            res = bg._call_backbone_captured(model, mx.array([ids[pos:pos + rows]]), cache, n_confirmed=1,
                                             capture_layer_ids=TAPS)
            mx.eval(res[0], *res[3])
            arrays[f"r{rows}_b{i}_logits"] = np.array(res[0].astype(mx.float32))
            for t, c in zip(TAPS, res[3]):
                arrays[f"r{rows}_b{i}_tap{t}"] = np.array(c.astype(mx.float32))
            bg._clear_rollback(cache)
            pos += rows
        for s in range(4):
            o = model(mx.array([[ids[pos + s]]]), cache=cache)
            mx.eval(o)
            arrays[f"r{rows}_dec{s}"] = np.array(o.astype(mx.float32))
    np.savez(out, **arrays)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    import tempfile
    import numpy as np
    args = sys.argv[1:]
    n_ctx = int(args[0]) if args else 1024
    n_blocks = int(args[1]) if len(args) > 1 else 6
    tmp = Path(tempfile.mkdtemp(prefix="wide-rows-"))
    files = {}
    for arm, env in (("off", OFF), ("on", ON)):
        files[arm] = tmp / f"{arm}.npz"
        e = {k: v for k, v in os.environ.items() if k not in env}
        e.update({k: v for k, v in env.items() if v})
        subprocess.run([sys.executable, "-I", __file__, "--child", str(files[arm]), str(n_ctx), str(n_blocks)],
                       env=e, check=True, stdout=subprocess.DEVNULL)
    a, b = np.load(files["off"]), np.load(files["on"])
    failed = False
    print(f"wide switches {ON} vs defaults; {n_blocks} blocks per width at {n_ctx} context")
    for rows in ROWS:
        keys = [k for k in a.files if k.startswith(f"r{rows}_")]
        diff = [k for k in keys if not np.array_equal(a[k], b[k], equal_nan=True)]
        nval = sum(int((a[k] != b[k]).sum()) for k in diff)
        worst = max((float(np.abs(np.where(np.isfinite(a[k]) & np.isfinite(b[k]), a[k] - b[k], 0)).max()) for k in diff),
                    default=0.0)
        # a 1-2-row full-attention remainder chunk (4 + 4 + 2 ...) ran kernel A in "off"
        excused = rows % 4 in (1, 2)
        ok = not diff or excused
        failed |= not ok
        print(f"{rows} rows: {'PASS' if not diff else ('differs (expected: kernel A remainder)' if excused else 'FAIL')}"
              f"  {len(keys) - len(diff)} of {len(keys)} arrays bit-identical"
              + (f"; {nval} values differ, max |diff| {worst:.3g}; first {diff[:3]}" if diff else ""))
    print("FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
