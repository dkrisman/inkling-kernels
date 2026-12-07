#!/bin/bash
# E102 (PR rerun of E101's harness): the fix rebased on oMLX main 546aa681 (after #6045), branch
# fix/inkling2-batched-predraft-gate (~/src/omlx-main: predraft between copies only for drafters that opt in, Qwen4)
# vs oMLX main at 546aa681 (~/src/omlx-main-base on PYTHONPATH), stock (no hook), production's
# settings, side server :8011, fresh data folder per arm-round, arms alternated over ROUNDS; concurrency 8/16/32 x 2 runs.
# Both arms load probe/ (counts batched steps and predrafts; E100_OLD_GATE unset).
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-main-predraft/ab-fix.sh [ROUNDS]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-2}
BM=$HOME/src/inkling-research/omlx-main-env/bin/omlx; PR=$T/research/omlx-main-predraft/probe
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  arms=(main fix); [ $((r % 2)) = 0 ] && arms=(fix main)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$OUT/base-$lab; pp=$PR; [ $arm = main ] && pp=$HOME/src/omlx-main-base:$PR
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    env -u PYTHONPATH -u E100_OLD_GATE PYTHONPATH=$pp nohup $BM serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path "$base" > "$OUT/side-$lab.log" 2>&1 &
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T) probe $(grep -a -c 'E100 probe on' "$OUT/side-$lab.log")"
    timeout 3600 python3 tools/concurrency_bench.py e102-$lab --levels 8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') counts $(grep -a 'E100 counts' "$OUT/side-$lab.log" | tail -1 | sed 's/.*counts //')"
  done
done
