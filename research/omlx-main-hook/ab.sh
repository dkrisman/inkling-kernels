#!/bin/bash
# E104: the hook with production's switches, oMLX 0.8.5 (production) vs oMLX main (~/src/omlx-main-base on PYTHONPATH,
# main env; #6045 and #6074 in) vs main with its relaxed predraft gate lifted (INKLING_NATIVE_PREDRAFT_LIFT=1).
# Side server :8011, fresh data folder per arm-round, arm order reversed in round 2. Per arm-round: chat_bench
# code/prose/explain x 2 runs (single requests), concurrency 6/8/16/32 x 2 runs.
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-main-hook/ab.sh [ROUNDS]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-2}; M=mlx-community--Inkling-2-Mini-oQ4e-mtp
B85=$HOME/.local/share/omlx-0.8.5/bin/omlx; BM=$HOME/src/inkling-research/omlx-main-env/bin/omlx; MAIN=$HOME/src/omlx-main-base
export INKLING_BENCH=${INKLING_BENCH:-bench}
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  arms=(p085 main lift); [ $((r % 2)) = 0 ] && arms=(lift main p085)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$OUT/base-$lab
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    if [ $arm = p085 ]; then
      (export OMLX_BIN=$B85; source tools/live_env.sh; OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &)
    else
      (export OMLX_BIN=$BM; source tools/live_env.sh; [ $arm = lift ] && export INKLING_NATIVE_PREDRAFT_LIFT=1
       SIDE_PYPATH=$MAIN OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &)
    fi
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T)"
    (cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 1800 python3 chat_bench.py $M e104-$lab --runs 2 --prompts code,prose,explain 2>&1 | grep -v -i key | grep "e104-$lab ")
    timeout 3600 python3 tools/concurrency_bench.py e104-$lab --levels 6,8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') native: $(grep -a 'native predraft: oMLX' "$OUT/side-$lab.log" | tail -1 | sed 's/.*batched predraft //' | cut -c1-60) | $(grep -a 'accept kernel misses' "$OUT/side-$lab.log" | tail -1 | sed 's/.*inkling-kernels: //')"
  done
done
