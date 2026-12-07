#!/bin/bash
R=~/src/inkling-research/port-084; S=$R/port; source ~/src/inkling-kernels/tools/live_env.sh
B3=~/src/inkling-research/omlx-base-e45a; B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx
up() { for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && return; sleep 2; done; }
down() { pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for arm in prod prod-noroute port port-noroute; do
  extra=""; [ "${arm#*-}" = noroute ] && extra="INKLING_DSPARK_LONG_WEIGHTS="
  case $arm in prod*) env $extra OMLX_BASE=$B3 nohup $R/tools/side.sh "$LIVE_KERNELS" > $S/side-gr-$arm.log 2>&1 & ;;
               port*) env $extra OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4 nohup $R/tools/side.sh "$LIVE_KERNELS" > $S/side-gr-$arm.log 2>&1 & ;; esac
  up
  echo "$arm: $(cd bench && OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp gr-$arm --runs 1 --temperature 0 2>&1 | grep -v -i key | grep "gr-$arm" | awk '{printf "%s %s  ", $2, $8}')"
  echo "   $(grep -a 'MTP\[' $S/side-gr-$arm.log | grep 'tokens=1024' | grep -o 'tok/cycle=[0-9.]*' | tr '\n' ' ')"
  down
done
