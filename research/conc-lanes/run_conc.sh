#!/bin/bash
# Concurrency arms on a side oMLX :8011 (fresh data folder each, production settings) plus per-arm env.
#   GPULOCK_WHO=lead ./run_conc.sh OUTDIR "label:ENV=V ..." ...
# LEVELS (1,2,3,4), ROUNDS (3), SHORT=1 adds short_request_bench, CHECK=1 adds the temperature-0 check.
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "conc lanes $*" --eta "${GPULOCK_ETA:-40}" -- "$0" "$@"; fi
S=$HOME/src/inkling-kernels/tools; OUT=$1; shift; mkdir -p $OUT
source $S/live_env.sh
stop() { pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 2
         echo "AGXResource after stop: $(ioclasscount AGXResource)"; }
for spec in "$@"; do
  name=${spec%%:*}; envs=${spec#*:}; [ "$envs" = "$spec" ] && envs=""
  stop
  echo "##### $name: $envs"
  env $envs nohup $S/side.sh "$LIVE_KERNELS" > $OUT/side-$name.log 2>&1 &
  for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  python3 $S/concurrency_bench.py $name --levels ${LEVELS:-1,2,3,4} --rounds ${ROUNDS:-3} 2>&1 | grep -v -i key
  [ "${SHORT:-0}" = 1 ] && python3 $S/short_request_bench.py $name --long 2 --rounds 3 2>&1 | grep -v -i key
  [ "${CHECK:-0}" = 1 ] && python3 $S/concurrent_output_check.py $name --tokens 400 --stagger 0.7 --trials 3 --alone-runs 2 2>&1 | grep -v -i key
  grep -i "error\|traceback" $OUT/side-$name.log | head -5
done
stop
