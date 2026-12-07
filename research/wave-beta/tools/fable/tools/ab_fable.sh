#!/bin/bash
# ab_fable.sh rounds "label:ENV=V ENV2=V" ... : tools/ab_host.sh of the repo, with the FABLE scratch
# hook loaded in front (so FABLE_* switches work) and FABLE_REPO selecting the kernel tree per arm.
# Refuses to start if something already listens on :8011 (it never kills a server it did not start).
#   OUT=dir RUNS=2 ab_fable.sh 3 "base:" "new:FABLE_LAZY_RB=1"
# Refuses an OUT that already holds results (APPEND=1 to add rounds to one): look before you reuse a name.
S=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:?set OUT}
if [ -z "$APPEND" ] && ls "$OUT"/res-*.txt >/dev/null 2>&1; then echo "$OUT already holds results; choose another OUT (or APPEND=1)" >&2; exit 2; fi
mkdir -p $OUT
if [ -n "$(lsof -t -iTCP:8011 -sTCP:LISTEN)" ]; then echo "port 8011 is in use; not starting" >&2; exit 2; fi
source $HOME/src/inkling-kernels/tools/live_env.sh
rounds=$1; shift
for r in $(seq 1 $rounds); do
  for spec in "$@"; do
    name=${spec%%:*}; envs=${spec#*:}; [ "$envs" = "$spec" ] && envs=""
    label=$name-r$r
    env INKLING_PROBE=${PROBE-3} $envs nohup $S/side_fable.sh $LIVE_KERNELS > $OUT/side-$label.log 2>&1 &
    for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    (cd bench && OMLX_URL=http://127.0.0.1:8011 timeout 1500 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp $label --runs ${RUNS:-2} ${CB_ARGS:-} 2>&1 \
       | grep -v -i key | grep "$label" > $OUT/res-$label.txt)
    echo "$label: $(awk '$8+0>0 {s[$2]+=$8; n[$2]++; t+=$8; c++} END {for (k in s) printf "%s %.1f ", k, s[k]/n[k]; printf "mean %.1f", t/c}' $OUT/res-$label.txt)"
    pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
  done
done
