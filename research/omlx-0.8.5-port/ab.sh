#!/bin/bash
# This tree with production's switches on oMLX 0.8.4 vs 0.8.5, side server, arms interleaved over ROUNDS.
# Each arm-round: chat prompts (2 runs), edit (1 run, 4,096 tokens), concurrency 1/2/4/8/16/32.
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-2}
export INKLING_BENCH=${INKLING_BENCH:-bench}
B84=$HOME/.local/share/omlx-0.8.4/bin/omlx; B85=$HOME/src/inkling-research/omlx-085-env/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  arms=(v84 v85); [ $((r % 2)) = 0 ] && arms=(v85 v84)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; bin=$B84; [ $arm = v85 ] && bin=$B85
    stop
    (export OMLX_BIN=$bin; source tools/live_env.sh; nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &)
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T)"
    for spec in "chat|--runs 2" "edit|--runs 1 --prompts edit --max-tokens 4096"; do
      t=${spec%%|*}; args=${spec#*|}
      (cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 1500 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp p85-$lab-$t $args 2>&1 | grep -v -i key | grep "p85-$lab-$t")
    done
    timeout 2400 python3 tools/concurrency_bench.py p85-$lab --levels 1,2,4,8,16,32 --rounds 1 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}')"
  done
done
