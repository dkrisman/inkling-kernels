#!/bin/bash
# ab_host.sh rounds "label:ENV=V ENV2=V" ... : side-server chat A/B. Every arm gets the production
# environment (tools/live_env.sh, keep it in step with the launcher, examples/omlx-inkling.sh) plus its own
# overrides, a fresh oMLX on 127.0.0.1:8011 per arm and round (arms interleaved), and the probe3
# timeline. Prints chat tok/s per prompt per arm; analyze with tools/ab_analyze.py $OUT [base_arm]
# (tokens per cycle and ms per cycle from the MTP log lines).
#   OUT=/tmp/ab-x RUNS=2 tools/ab_host.sh 4 "base:" "new:INKLING_FOO=1"
# ROTATE=1 rotates the arm order each round (an arm that always runs first reads about +0.02 ms).
# RUNS: chat_bench runs per prompt (default 2); CB_ARGS: extra chat_bench arguments, e.g.
# "--prompts edit --max-tokens 4096". 4 rounds x 2 runs take about 15 minutes for two arms.
# To switch a production setting off in an arm, override it (INKLING_GATE= or INKLING_MOE_K1G=0).
# GPU turn lock for the whole run (tools/gpulock.py; GPULOCK_WHO names you; re-entrant under GPULOCK_HELD)
if [ -z "${GPULOCK_HELD:-}" ]; then exec "$(cd "$(dirname "$0")" && pwd)/gpulock.py" run --who "${GPULOCK_WHO:-unnamed}" --note "$(basename "$0") $*" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
BENCH=${INKLING_BENCH:-$(cd "$(dirname "$0")/.." && pwd)/bench}; [ -f "$BENCH/chat_bench.py" ] || BENCH=$(cd "$(dirname "$0")/.." && pwd)/release/bench
S=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-/tmp/inkling-ab}; mkdir -p $OUT
source $S/live_env.sh
rounds=$1; shift
for r in $(seq 1 $rounds); do
  arms=("$@")
  if [ -n "${ROTATE:-}" ]; then          # ROTATE=1: round r starts with arm (r-1) mod n, so no arm always runs first
    n=${#arms[@]}; o=$(( (r - 1) % n )); arms=("${arms[@]:$o}" "${arms[@]:0:$o}")
  fi
  for spec in "${arms[@]}"; do
    name=${spec%%:*}; envs=${spec#*:}; [ "$envs" = "$spec" ] && envs=""
    label=$name-r$r
    pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
    env INKLING_PROBE=3 $envs nohup $S/side.sh $LIVE_KERNELS > $OUT/side-$label.log 2>&1 &
    for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    (cd "$BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 1500 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp $label --runs ${RUNS:-2} ${CB_ARGS:-} 2>&1 \
       | grep -v -i key | grep "$label" > $OUT/res-$label.txt)
    echo "$label: $(awk '$8+0>0 {s[$2]+=$8; n[$2]++; t+=$8; c++} END {for (k in s) printf "%s %.1f ", k, s[k]/n[k]; printf "mean %.1f", t/c}' $OUT/res-$label.txt) | $(grep -a 'probe3' $OUT/side-$label.log | tail -1 | sed 's/.*probe3: //')"
  done
done
lsof -t -iTCP:8011 -sTCP:LISTEN | xargs -r kill
