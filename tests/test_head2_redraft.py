#!/usr/bin/env python3
"""head2's redraft after a redraw, on stock-head cycles too, checked without a GPU or a server.

  INKLING_HEAD2=4096 INKLING_DRAFT=fuse,accept $OMLX_PY -I tests/test_head2_redraft.py

A cycle whose acceptance kernel overflowed (host[-1] == 0) is redrawn by oMLX, but the next block was
queued before the host read the packet. head2's settle wrapper must record what the redraw committed
(accepted drafts + the token after them) whether or not the two-stage head ran, and adopt_predraft
must then redraft from it; a valid packet must record nothing.
"""
import os
import sys
from pathlib import Path

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
os.environ.setdefault("INKLING_HEAD2", "4096")
os.environ.setdefault("INKLING_DRAFT", "fuse,accept")
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

K = 3
fake = {}


def orig_settle(host, sampler, combined_lp, drafts, draft_accept_lps):
    return fake["out"]


bg._settled_verify = orig_settle
import head2 as H2  # noqa: E402

assert H2.activate(), "head2 did not activate"
ok = True
for valid, m in ((0, 1), (0, 3), (1, 2)):
    # out = [m, d1..dK, after_1..after_K, bonus]: m drafts accepted, then the token after them
    out = [m, 11, 12, 13, 21, 22, 23, 99]
    fake["out"] = out
    H2._CYCLE.update(ts=None, certified=False, pre=("gen", "cap"), redraw=None)
    got = bg._settled_verify([0] * 4 + [valid], None, None, None, None)
    want = None if valid else ("gen", "cap", out[1:1 + m] + [out[1 + K + m] if m < K else out[1 + 2 * K]])
    res = got == out and H2._CYCLE["redraw"] == want
    print(f"valid {valid} accepted {m}: redraw {H2._CYCLE['redraw']} {'ok' if res else 'WRONG (want %s)' % (want,)}")
    ok &= res
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
