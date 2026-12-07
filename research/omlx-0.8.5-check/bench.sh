#!/bin/bash
# E93: stock oMLX 0.8.5 vs stock 0.8.4 vs our stack on 0.8.4 (production settings), side server :8011.
# Arms interleaved and rotated over ROUNDS; each arm-round: a fresh server with its own data folder
# (production's settings.json / model_settings.json copied: MTP fixed depth 2, max 32 concurrent).
#   bench.sh [ROUNDS]     (run under gpulock + memguard)
S=$(cd "$(dirname "$0")" && pwd); K=~/src/inkling-kernels; M=mlx-community--Inkling-2-Mini-oQ4e-mtp
B84=~/.local/share/omlx-0.8.4/bin/omlx; B85=~/src/inkling-research/omlx-085-env/bin/omlx
export INKLING_BENCH=${INKLING_BENCH:-bench}
ROUNDS=${1:-2}; ARMS=(s84 s85 ours84)
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  n=${#ARMS[@]}; o=$(( (r - 1) % n )); arms=("${ARMS[@]:$o}" "${ARMS[@]:0:$o}")
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$S/base-$lab
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    case $arm in
      s84) env -u PYTHONPATH nohup $B84 serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path "$base" > $S/side-$lab.log 2>&1 & ;;
      s85) env -u PYTHONPATH nohup $B85 serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path "$base" > $S/side-$lab.log 2>&1 & ;;
      ours84) (source $K/tools/live_env.sh; OMLX_BASE="$base" INKLING_PROBE=3 nohup $K/tools/side.sh $LIVE_KERNELS > $S/side-$lab.log 2>&1 &) ;;
    esac
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T) AGX $(ioclasscount AGXResource | awk '{print $NF}')"
    for spec in "chat|--runs 2" "codesuite|--runs 1 --prompts codesuite" "edit|--runs 1 --prompts edit --max-tokens 4096"; do
      t=${spec%%|*}; args=${spec#*|}
      (cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 1500 python3 chat_bench.py $M e93-$lab-$t $args 2>&1 | grep -v -i key | grep "e93-$lab-$t")
    done
    timeout 2400 python3 $K/tools/concurrency_bench.py e93-$lab --levels 1,2,4,8,16,32 --rounds 1 --out $S/conc.jsonl 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|Error' $S/side-$lab.log) AGX $(ioclasscount AGXResource | awk '{print $NF}') hook $(grep -a -c 'inkling-kernels:' $S/side-$lab.log)"
  done
done
