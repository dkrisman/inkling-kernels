"""Report chat and edit separately and keep rounds together for a sensitivity check."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import runpy
import sys

import numpy as np

CHAT = ("code", "prose", "explain", "longctx")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path)
    args = parser.parse_args()
    folder = args.dir
    source = Path.home() / "src/inkling-kernels/tools/ab_analyze.py"
    sys.argv = [str(source), str(folder), "base"]
    captured = io.StringIO()
    with redirect_stdout(captured):
        rows = runpy.run_path(str(source))["rows"]
    assert "warning" not in captured.getvalue()
    print(captured.getvalue().split("\nvs base")[0])
    print("Four equally weighted chat prompts; edit is its own 4096-token workload.")
    for arm, ref in (("both","base"), ("neon","base"), ("both","neon")):
        for cohort in (CHAT, ("edit",)):
            for name in ("tps", "tpc", "ms_cycle"):
                ratios, variances, diffs, by_round = [], [], [], []
                for prompt in cohort:
                    copies = 1 if prompt=="edit" else 2
                    def sample(a):
                        x = np.array([d[name] for d in rows[a,prompt]])
                        assert len(x)==copies*4, (a,prompt,len(x))
                        return x
                    a,b=sample(arm),sample(ref)
                    ratio = a.mean()/b.mean()
                    ratios.append(ratio-1)
                    variances.append(ratio**2*(a.var(ddof=1)/(len(a)*a.mean()**2)
                                               +b.var(ddof=1)/(len(b)*b.mean()**2)))
                    diffs.append(a.mean()-b.mean())
                    by_round.append(a.reshape(4,copies).mean(1)/b.reshape(4,copies).mean(1)-1)
                rounds = np.mean(by_round,axis=0)
                print(f"{arm} vs {ref} {'chat' if cohort==CHAT else 'edit'} {name:8s} "
                      f"{100*np.mean(ratios):+.3f}% ± {100*np.sqrt(sum(variances))/len(cohort):.3f}% SE, "
                      f"abs {np.mean(diffs):+.4f}, rounds " + " ".join(f"{100*r:+.2f}" for r in rounds))
    pattern = re.compile(r"head2 request: two-stage on (\d+) blocks \(2/3/4 rows: (\d+)/(\d+)/(\d+)\), "
                         r"exact head on (\d+) calls \((\d+) of them.*?exact head (\d+) "
                         r"\(acceptance overflow (\d+), nucleus past the exact set (\d+), no certificate (\d+)\), "
                         r"next block drafted again (\d+)")
    fields = []
    for p in sorted(folder.glob("side-both-r*.log")):
        found = pattern.findall(p.read_text())
        assert len(found)>=9, (p,len(found))
        fields.extend(found)
    totals = np.array(fields,dtype=int).sum(axis=0)
    print("Active combined-head counters (including warm-up), staged / 2r / 3r / 4r / full / sampler / "
          "redrawn / overflow / nucleus / no certificate / redrafted:", *totals)


if __name__ == "__main__":
    main()
