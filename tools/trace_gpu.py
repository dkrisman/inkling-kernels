#!/usr/bin/env python3
"""Summarize GPU activity for one process from an exported xctrace metal-gpu-intervals table.

Usage: trace_gpu.py EXPORT.xml PROCESS_SUBSTR [--window-s 0.8]
Looks at the last WINDOW seconds of that process's GPU intervals (the steady
decode loop) and reports GPU busy fraction, interval count and idle gaps.
"""

import argparse
import statistics as st
import xml.etree.ElementTree as ET


def rows(path):
    ids = {}
    root = ET.parse(path).getroot()
    node = root.find("node")
    cols = [c.findtext("mnemonic") for c in node.find("schema").findall("col")]
    for row in node.findall("row"):
        vals = {}
        for col, el in zip(cols, list(row)):
            if "ref" in el.attrib:
                el = ids[el.attrib["ref"]]
            elif "id" in el.attrib:
                ids[el.attrib["id"]] = el
            for sub in el.iter():
                if "id" in sub.attrib:
                    ids[sub.attrib["id"]] = sub
            vals[col] = el
        yield vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("proc")
    ap.add_argument("--window-s", type=float, default=0.8)
    a = ap.parse_args()
    iv = []
    for r in rows(a.xml):
        p = r.get("process")
        if p is None or a.proc not in (p.attrib.get("fmt") or ""):
            continue
        start = int(r["start"].text)
        dur = int(r["duration"].text)
        iv.append((start, start + dur, r["channel-name"].attrib.get("fmt")))
    iv.sort()
    end = max(e for _, e, _ in iv)
    w0 = end - int(a.window_s * 1e9)
    win = [x for x in iv if x[0] >= w0]
    chans = {}
    for s, e, c in win:
        chans[c] = chans.get(c, 0) + 1
    busy, cur_s, cur_e, gaps = 0, None, None, []
    for s, e, _ in win:
        if cur_e is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
    busy += cur_e - cur_s
    span = win[-1][1] - win[0][0]
    print(f"window {span / 1e6:.1f} ms: {len(win)} GPU intervals {chans}")
    print(f"GPU busy {busy / 1e6:.1f} ms ({100 * busy / span:.0f}%), {len(gaps)} idle gaps, "
          f"median gap {st.median(gaps) / 1e3 if gaps else 0:.1f} us, total idle {sum(gaps) / 1e6:.1f} ms")
    durs = [e - s for s, e, _ in win]
    print(f"interval duration median {st.median(durs) / 1e3:.1f} us, max {max(durs) / 1e3:.1f} us")


if __name__ == "__main__":
    main()
