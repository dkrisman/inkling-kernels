#!/bin/bash
# E97: one native-arm side server with probe2, 8 and 16 requests once. OUT=dir
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?}; mkdir -p "$OUT"; base=$OUT/base; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
(export OMLX_BIN=$HOME/.local/share/omlx-0.8.5/bin/omlx; source tools/live_env.sh; unset INKLING_CONC_BATCH_PREDRAFT
 SIDE_PYPATH=$T/research/omlx-0.8.5-predraft/probe2 OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side.log" 2>&1 &)
for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
timeout 900 python3 tools/concurrency_bench.py e97p2 --levels 8,16 --rounds 1 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
grep -a -E "E97 probe2|Traceback" "$OUT/side.log" | cut -c25-260
