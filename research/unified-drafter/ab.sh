#!/bin/bash
# E107: one drafter for every prompt. Production (Intuit's drafter, E51's trunk routed for prompts of 1,024+ tokens,
# single requests only) vs the E51 checkpoint as the only drafter (INKLING_DSPARK_WEIGHTS=<E51>, no routing), same gate.
# Side server :8011, arms rotated (tools/ab_host.sh, probe3 timeline in both arms): chat 6 rounds x 2 runs, code
# suite 6 x 2, edit 4 x 2; then concurrency without probes, 3 rounds, order alternated: 8/16/32 short chat prompts x 2
# runs and 8 requests of the ~11k-token prompt x 1 run.
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/unified-drafter/ab.sh [parts]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; PARTS=${1:-1234}
export INKLING_BENCH=${INKLING_BENCH:-bench}
E=$HOME/models-intuit/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors
I=$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors
# Since E108 live_env.sh is the single-drafter setup, so the "prod" arm (production as it was in E107) is set explicitly.
PROD="INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$I INKLING_DSPARK_LONG_WEIGHTS=1024:$E"
UNI="INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$E INKLING_DSPARK_LONG_WEIGHTS="
case $PARTS in *1*) echo "##### chat $(date +%T)"; OUT=$OUT/chat ROTATE=1 RUNS=2 tools/ab_host.sh 6 "prod:$PROD" "uni:$UNI";; esac
case $PARTS in *2*) echo "##### code suite $(date +%T)"; OUT=$OUT/code ROTATE=1 RUNS=2 CB_ARGS="--prompts codesuite" tools/ab_host.sh 6 "prod:$PROD" "uni:$UNI";; esac
case $PARTS in *3*) echo "##### edit $(date +%T)"; OUT=$OUT/edit ROTATE=1 RUNS=2 CB_ARGS="--prompts edit --max-tokens 4096" tools/ab_host.sh 4 "prod:$PROD" "uni:$UNI";; esac
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
case $PARTS in *4*)
  echo "##### concurrency $(date +%T)"; mkdir -p "$OUT/conc"
  for r in 1 2 3; do
    arms=(prod uni); [ $((r % 2)) = 0 ] && arms=(uni prod)
    for arm in "${arms[@]}"; do
      lab=$arm-r$r; base=$OUT/conc/base-$lab; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
      stop
      (source tools/live_env.sh; if [ $arm = uni ]; then export $UNI; else export $PROD; fi; OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/conc/side-$lab.log" 2>&1 &)
      for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
      echo "## $lab start $(date +%T)"
      timeout 3600 python3 tools/concurrency_bench.py e107-$lab --levels 8,16,32 --rounds 2 --out "$OUT/conc/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
      timeout 3600 python3 tools/concurrency_bench.py e107-$lab-long --levels 8 --rounds 1 --prompts longctx --out "$OUT/conc/conc-long.jsonl" 2>&1 | grep -v -i key | grep "n="
      stop
      echo "## $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/conc/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') drafter: $(grep -a -c 'DSpark drafter weights from' "$OUT/conc/side-$lab.log") long-trunk lines $(grep -a -c 'per-request long-context' "$OUT/conc/side-$lab.log")"
    done
  done;; esac
echo "##### end $(date +%T)"
