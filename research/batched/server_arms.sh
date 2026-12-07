#!/bin/bash
# Side-server throughput per arm on production settings (tools/live_env.sh), arms interleaved (E70).
#   GPULOCK_WHO=lead research/batched/server_arms.sh OUTDIR "label:ENV=V ..." ...    (LEVELS 12,16,24,32; ROUNDS 2)
# Give each arm twice (base-a, x-a, base-b, x-b) to interleave. Logs and bench lines go to OUTDIR.
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "server arms $*" --eta "${GPULOCK_ETA:-40}" -- "$0" "$@"; fi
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
  python3 $S/concurrency_bench.py $name --levels ${LEVELS:-12,16,24,32} --rounds ${ROUNDS:-2} 2>&1 | grep -v -i key | grep "n="
  grep -a "split-K\|batch kernels\|fused 8-bit" $OUT/side-$name.log | sed "s/.*WARNING - //" | tail -4
  grep -i "traceback" $OUT/side-$name.log | head -3
done
stop
