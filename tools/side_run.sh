#!/bin/bash
# usage: OUT=dir side_run.sh <kernels> <label> [ENV=...]   (logs to $OUT, default /tmp/inkling-ab)
BENCH=${INKLING_BENCH:-$(cd "$(dirname "$0")/.." && pwd)/bench}; [ -f "$BENCH/chat_bench.py" ] || BENCH=$(cd "$(dirname "$0")/.." && pwd)/release/bench
mkdir -p "${OUT:-/tmp/inkling-ab}"
# side_run.sh <kernels> <label> [extra env...]: restart side oMLX on :8011 and run the chat bench once
SP=$(dirname "$0")
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
k=$1; label=$2; shift 2
env "$@" nohup $SP/side.sh "$k" > ${OUT:-/tmp/inkling-ab}/side-$label.log 2>&1 &
for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
cd "$BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 900 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp $label --runs ${RUNS:-2} 2>&1 | grep -v -i key | grep "$label"
grep -a "installed on\|probe" ${OUT:-/tmp/inkling-ab}/side-$label.log | sed 's/.*WARNING - //' | tail -6
