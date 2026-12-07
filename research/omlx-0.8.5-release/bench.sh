#!/bin/bash
# E96: the release table on oMLX 0.8.5. Stock 0.8.5 (production's settings: MTP fixed depth 2, 32 concurrent) vs this
# tree's launcher switches on 0.8.5, side server :8011, arms interleaved and alternated over ROUNDS. Each arm-round:
# a fresh server with its own data folder; chat (2 runs), code suite (1), edit (2, 4,096 tokens), greedy (1,
# temperature 0), concurrency 1/2/4/8/16/32 (2 runs). Over 2 rounds: chat 4 runs, edit 4, code suite 2, greedy 2,
# concurrency 4 per level, as in the 0.8.4 table (E48, E51, E89).
#   OUT=dir GPULOCK_WHO=lead tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-0.8.5-release/bench.sh [ROUNDS]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-2}; M=mlx-community--Inkling-2-Mini-oQ4e-mtp
export INKLING_BENCH=${INKLING_BENCH:-bench}
B85=$HOME/.local/share/omlx-0.8.5/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  arms=(stock hook); [ $((r % 2)) = 0 ] && arms=(hook stock)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$OUT/base-$lab
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    case $arm in
      stock) env -u PYTHONPATH nohup $B85 serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path "$base" > "$OUT/side-$lab.log" 2>&1 & ;;
      hook) (export OMLX_BIN=$B85; source tools/live_env.sh; OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &) ;;
    esac
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T) AGX $(ioclasscount AGXResource | awk '{print $NF}')"
    for spec in "chat|--runs 2" "codesuite|--runs 1 --prompts codesuite" "edit|--runs 2 --prompts edit --max-tokens 4096" "greedy|--runs 1 --temperature 0"; do
      t=${spec%%|*}; args=${spec#*|}
      (cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 2400 python3 chat_bench.py $M e96-$lab-$t $args 2>&1 | grep -v -i key | grep "e96-$lab-$t")
    done
    timeout 3600 python3 tools/concurrency_bench.py e96-$lab --levels 1,2,4,8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') hook $(grep -a -c 'inkling-kernels:' "$OUT/side-$lab.log")"
  done
done
