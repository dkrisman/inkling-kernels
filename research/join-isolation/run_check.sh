#!/bin/bash
# Join isolation check (temperature 0) on a side oMLX :8011 with production settings plus per-arm overrides.
#   GPULOCK_WHO=lead ./run_check.sh OUTDIR "label:ENV=V ..." ...
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "join isolation check $*" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
S=$HOME/src/inkling-kernels/tools; OUT=$1; shift; mkdir -p $OUT
source $S/live_env.sh
for spec in "$@"; do
  name=${spec%%:*}; envs=${spec#*:}; [ "$envs" = "$spec" ] && envs=""
  pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
  k=$LIVE_KERNELS; case " $envs " in *" STOCK=1 "*) k="";; esac   # STOCK=1: no inkling hook at all
  env $envs nohup $S/side.sh "$k" > $OUT/side-$name.log 2>&1 &
  for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  if [ "${CHECK:-}" = logprob ]; then python3 $(dirname "$0")/logprob_check.py $name --tokens ${TOKENS:-400} --solo ${ALONE:-3} --stagger ${STAGGER:-0.7} 2>&1 | grep -v -i key | tee $OUT/lp-$name.txt; continue; fi
  python3 $S/concurrent_output_check.py $name --tokens ${TOKENS:-400} --stagger ${STAGGER:-0.7} --trials ${TRIALS:-3} --alone-runs ${ALONE:-2} 2>&1 | grep -v -i key | tee $OUT/check-$name.txt
done
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid
