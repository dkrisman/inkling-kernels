#!/bin/bash
set -euo pipefail
REPO=~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels
OUT=~/src/inkling-research/wave-beta/neon-scratch/trace-live
mkdir -p "$OUT"
rm -rf "$OUT"/ev "$OUT"/tr-*.trace "$OUT"/tr-*.xml "$OUT"/tr-*.offset "$OUT"/tr-live.txt
mkdir -p "$OUT/ev"

source "$REPO/tools/live_env.sh"

pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN || true)
if [ -n "$pid" ]; then
  kill "$pid"
  while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null 2>&1; do sleep 1; done
fi

env INKLING_PROBE=4 INKLING_PROBE_EVENTS="$OUT/ev" \
  nohup "$REPO/tools/side.sh" "$LIVE_KERNELS" > "$OUT/side-live.log" 2>&1 &
SPID_WAIT=0
for i in $(seq 1 90); do
  if curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200; then
    SPID_WAIT=1
    break
  fi
  sleep 2
done
if [ "$SPID_WAIT" -ne 1 ]; then
  echo "Side server failed to start"
  tail -n 40 "$OUT/side-live.log"
  exit 1
fi

cd bench
M=mlx-community--Inkling-2-Mini-oQ4e-mtp
OMLX_URL=http://127.0.0.1:8011 timeout 600 python3 chat_bench.py "$M" warm-live --runs 1 >/dev/null 2>&1
spid=$(lsof -t -iTCP:8011 -sTCP:LISTEN)
echo "Tracing side server PID $spid"

for p in code prose explain longctx; do
  (OMLX_URL=http://127.0.0.1:8011 timeout 600 python3 chat_bench.py "$M" tr-live --runs 1 --prompts "$p" --max-tokens 1536 2>&1 \
     | grep -v -i key | grep "tr-live" >> "$OUT/tr-live.txt" || true) &
  bench=$!
  sleep 2.5
  xctrace record --template 'Metal System Trace' --attach "$spid" --time-limit 2500ms --output "$OUT/tr-live-$p.trace" >/dev/null 2>&1
  xctrace export --input "$OUT/tr-live-$p.trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]' > "$OUT/tr-live-$p.xml" 2>/dev/null
  xctrace export --input "$OUT/tr-live-$p.trace" --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-application-command-buffer-submissions"]' \
    > "$OUT/tr-live-$p-metal-application-command-buffer-submissions.xml" 2>/dev/null
  wait "$bench"
done

lsof -t -iTCP:8011 -sTCP:LISTEN | xargs -r kill || true
echo "=== chat_bench results ==="
cat "$OUT/tr-live.txt" || true
echo "=== MTP log tail ==="
grep -a -E "MTP\[|depth gate" "$OUT/side-live.log" | tail -n 12 || true
