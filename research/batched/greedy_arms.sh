#!/bin/bash
# Greedy outputs of N simultaneous requests per side-server arm, two runs each (E68).
#   GPULOCK_WHO=lead research/batched/greedy_arms.sh OUTDIR "label:ENV=V ..." ...      (N: 16, TOKENS: 400)
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "greedy arms $*" --eta "${GPULOCK_ETA:-15}" -- "$0" "$@"; fi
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
  for r in 1 2; do python3 $S/batched_greedy_check.py $OUT/$name-$r.json --n ${N:-16} --tokens ${TOKENS:-400} 2>&1 | grep -v -i key; done
  grep -i "traceback" $OUT/side-$name.log | head -3
done
stop
