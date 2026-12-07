#!/bin/bash
# Side server on :8011 from this tree with production's switches on an oMLX install (default 0.8.5):
# chat prompts once, concurrency 1/4/8/16/32 once; errors and hook lines from the log.
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"
export OMLX_BIN=${OMLX_BIN:-$HOME/src/inkling-research/omlx-085-env/bin/omlx}
export INKLING_BENCH=${INKLING_BENCH:-bench}
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
stop
(source tools/live_env.sh; nohup tools/side.sh $LIVE_KERNELS > "$OUT/server.log" 2>&1 &)
for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
(cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 900 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp smoke --runs 1 2>&1 | grep -v -i key | grep smoke)
timeout 1800 python3 tools/concurrency_bench.py smoke --levels ${LEVELS:-1,4,8,16,32} --rounds 1 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
stop
echo "== errors: $(grep -a -c -E 'Traceback|ERROR' "$OUT/server.log")"
grep -a -E "Error|error" "$OUT/server.log" | grep -v -i "api_key" | sort | uniq -c | sort -rn | head -8 | cut -c1-220
echo "== hook lines"; grep -a "inkling-kernels:" "$OUT/server.log" | grep -v "drafter route\|conc: [0-9]* requests" | sed 's/^.*inkling-kernels: //' | sort -u | cut -c1-160 | head -40
