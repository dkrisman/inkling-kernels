#!/bin/bash
# E109: live draft acceptance of each drafter on the broad held-out prompt set (tools/accept_bench.py), side server :8011
# on production's switches, a fresh data folder per arm.
#   lanes3   pool 8, INKLING_CONC_BATCH=99 INKLING_GATE_FORCE=3: every request on the single-request path with 3 drafts
#            every cycle, so a1, a2|1 and a3|2 are all of every cycle (the measure used); prose repeated to 40 requests
#   batched  pool 16, INKLING_GATE_FORCE=2: oMLX's batched MTP (fixed 2 drafts) while 5+ requests of a wave remain; the
#            force keeps the lane cycles below that at 2 drafts too, so a2|1 is of every cycle
# Arms: bundled (the model's own drafter), intuit (intuit/Inkling-2-Mini-dspark), e51 (production's, E108).
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/drafter-085/accept.sh MODE "ARMS" [accept_bench args]
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; MODE=${1:?batched|lanes3}; ARMS=${2:-bundled intuit e51}; shift 2
export INKLING_BENCH=${INKLING_BENCH:-bench}
I=$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors
E=$HOME/models-intuit/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for arm in $ARMS; do
  case $arm in
    bundled) W="INKLING_DSPARK_WEIGHTS=";;
    intuit)  W="INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$I";;
    e51)     W="INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$E";;
    *=*)     W="INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=${arm#*=}"; arm=${arm%%=*};;   # name=/path/to/checkpoint
  esac
  case $MODE in
    batched) X="INKLING_GATE_FORCE=2"; ARGS="--pool 16 --min-req 40";;
    lanes3)  X="INKLING_CONC_BATCH=99 INKLING_GATE_FORCE=3"; ARGS="--pool 8 --min-req 40";;
  esac
  lab=$MODE-$arm; base=$OUT/base-$lab; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
  stop
  (source tools/live_env.sh; export $W INKLING_DSPARK_LONG_WEIGHTS= INKLING_LOG_UIDS=1 $X; OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  echo "## $lab start $(date +%T)"
  python3 tools/accept_bench.py $lab --log "$OUT/side-$lab.log" --out "$OUT/accept.jsonl" $ARGS "$@" 2>&1 | grep --line-buffered -v -i key | tee "$OUT/accept-$lab.txt"
  stop
  echo "## $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') drafter: $(grep -a 'DSpark drafter weights from' "$OUT/side-$lab.log" | tail -1 | sed 's/.*weights from //' | xargs -n1 basename 2>/dev/null)"
done
echo "##### end $(date +%T)"
