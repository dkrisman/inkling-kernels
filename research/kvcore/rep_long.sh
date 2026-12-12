#!/bin/bash
# kvcore: rep_long.py on a side server (:8011, production's kernels and switches) per arm; an arm is NAME[:VAR=VAL,...].
# Per arm and size: every restored request's backbone ms per cycle and tokens per cycle from the server's finish lines,
# their means, and backbone ms per token.
#   OUT=dir SIZES=120000,211000 N=8 tools/gpulock.py run --who lead --note "rep long" --eta 12 -- research/small/memguard.sh -- research/kvcore/rep_long.sh "live auto:INKLING_KV_CHUNK=auto"
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; U=${MODEL:-${SIDE_MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}}; export SIDE_MODEL=$U
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for arm in $1; do
  IFS=: read name set_vars <<< "$arm"
  base=$OUT/base-$name; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/" || exit 1
  stop
  (source tools/live_env.sh; for kv in ${set_vars//,/ }; do export "$kv"; done
   OMLX_BASE="$base" nohup tools/side.sh "$LIVE_KERNELS" > "$OUT/side-$name.log" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  echo "##### $name (set ${set_vars:-nothing}) $(date +%T); host load $(uptime | sed 's/.*averages: //'); ffmpeg $(pgrep -x ffmpeg | wc -l | tr -d ' ')"
  python3 research/kvcore/rep_long.py $U --sizes ${SIZES:-120000,211000} --n ${N:-8} 2>&1 | grep -v -i key > "$OUT/requests-$name.txt"
  stop; rm -rf "$base/cache"
  python3 - "$OUT/side-$name.log" "$OUT/requests-$name.txt" <<'EOF'
import re, statistics as st, sys
log = open(sys.argv[1], errors="ignore").read()
rows = re.findall(r"MTP\[\d+\] finish=\S+ tokens=(\d+) cycles=(\d+) tok/cycle=([\d.]+) accept=\d+/\d+ \(([\d.]+)%\).*?timing\[backbone=([\d.]+)ms", log)
reqs = [l.split() for l in open(sys.argv[2]) if l.startswith("~")]
rows = [r for r in rows if int(r[0]) >= 100]
assert len(rows) == len(reqs), (len(rows), len(reqs))
by = {}
for q, (t, c, tpc, acc, b) in zip(reqs, rows):
    if q[1].startswith("again"):
        by.setdefault(q[0], []).append((float(b) / int(c), float(tpc), float(b) / int(t)))
for size, v in by.items():
    print(f"  {size}: {len(v)} restored requests; backbone ms per cycle {st.mean(x[0] for x in v):.2f} (each: {' '.join(f'{x[0]:.2f}' for x in v)}); "
          f"tokens per cycle {st.mean(x[1] for x in v):.2f}; backbone ms per token {st.mean(x[2] for x in v):.2f} (median {st.median(x[2] for x in v):.2f})")
EOF
  echo "  errors $(grep -a -c -E 'Traceback' "$OUT/side-$name.log")"
done
echo "##### end $(date +%T)"
