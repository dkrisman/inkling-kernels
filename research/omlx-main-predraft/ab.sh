#!/bin/bash
# E100: stock oMLX main (f7a8136f, ~/src/omlx-main; 0.8.5's native extensions, no native source changed) with #5941's
# predraft gate vs main with 0.8.5's gate restored, production's settings (MTP fixed depth 2, 32 concurrent), side server
# :8011, fresh data folder per arm-round, arms alternated over ROUNDS; concurrency 8/16/32 x 2 runs. Both arms load probe/.
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-main-predraft/ab.sh [ROUNDS]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-2}
BM=$HOME/src/inkling-research/omlx-main-env/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  arms=(merged old); [ $((r % 2)) = 0 ] && arms=(old merged)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$OUT/base-$lab; og=0; [ $arm = old ] && og=1
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    env -u PYTHONPATH PYTHONPATH=$T/research/omlx-main-predraft/probe E100_OLD_GATE=$og nohup $BM serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path "$base" > "$OUT/side-$lab.log" 2>&1 &
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T) $(grep -a -c 'E100 probe on' "$OUT/side-$lab.log") $(grep -a 'E100: 0.8.5' "$OUT/side-$lab.log")"
    timeout 3600 python3 tools/concurrency_bench.py e100-$lab --levels 8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') counts $(grep -a 'E100 counts' "$OUT/side-$lab.log" | tail -1 | sed 's/.*counts //')"
  done
done
