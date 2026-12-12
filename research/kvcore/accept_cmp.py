#!/usr/bin/env python3
"""kvcore M6: two arms of accept_long.py, request by request (same context and question).

  python3 research/kvcore/accept_cmp.py accept.jsonl BASE ARM
"""
import json
import math
import sys


def tpc(rows):
    s = {k: sum(r[k] for r in rows) for k in ("a1", "n1", "a2", "n2", "a3", "n3")}
    a1, a2, a3 = s["a1"] / max(s["n1"], 1), s["a2"] / max(s["n2"], 1), s["a3"] / max(s["n3"], 1)
    return 1 + a1 + a1 * a2 + a1 * a2 * a3, a1, a2, a3


path, base, arm = sys.argv[1:4]
rows = [json.loads(x) for x in open(path)]
by = {}
for r in rows:
    by.setdefault((r["context"], r["question"]), {})[r["label"]] = r
pairs = [(v[base], v[arm]) for v in by.values() if base in v and arm in v]
for name, sel in (("all", pairs), ("novel", [p for p in pairs if p[0]["kind"] == "novel"]), ("code", [p for p in pairs if p[0]["kind"] == "code"]),
                  ("first question (prefilled)", [p for p in pairs if not p[0]["restored"]]), ("later questions (restored)", [p for p in pairs if p[0]["restored"]])):
    if len(sel) < 2:
        continue
    b, a = tpc([p[0] for p in sel]), tpc([p[1] for p in sel])
    rel = a[0] / b[0] - 1
    jk = [tpc([p[1] for j, p in enumerate(sel) if j != i])[0] / tpc([p[0] for j, p in enumerate(sel) if j != i])[0] - 1 for i in range(len(sel))]
    se = math.sqrt((len(jk) - 1) / len(jk) * sum((x - sum(jk) / len(jk)) ** 2 for x in jk))
    print(f"{name}: {len(sel)} pairs; tokens per cycle {base} {b[0]:.4f}, {arm} {a[0]:.4f}: {100 * rel:+.2f}% +- {100 * se:.2f}; "
          f"a1 {b[1]:.4f} -> {a[1]:.4f}, a2|1 {b[2]:.4f} -> {a[2]:.4f}, a3|2 {b[3]:.4f} -> {a[3]:.4f}")
