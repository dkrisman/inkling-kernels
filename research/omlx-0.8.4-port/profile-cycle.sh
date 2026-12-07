#!/bin/bash
# Host profile of the cycle's post-sync window (sync -> next verify call), 0.8.3 vs 0.8.4, plus probe3 timeline.
R=~/src/inkling-research/port-084; S=$R/port; source ~/src/inkling-kernels/tools/live_env.sh
B3=~/src/inkling-research/omlx-base-e45a; B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx
up() { for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && return; sleep 2; done; }
down() { pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for arm in v083 v084; do
  rm -f $S/prof-$arm.pstats
  if [ $arm = v083 ]; then env INKLING_PROBE=3 INKLING_PROBE_PROFILE=$S/prof-$arm.pstats OMLX_BASE=$B3 nohup $R/tools/side.sh "$LIVE_KERNELS" > $S/side-prof-$arm.log 2>&1 &
  else env INKLING_PROBE=3 INKLING_PROBE_PROFILE=$S/prof-$arm.pstats OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4 nohup $R/tools/side.sh "$LIVE_KERNELS" > $S/side-prof-$arm.log 2>&1 & fi
  up
  (cd bench && OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp prof-$arm --runs 2 --prompts prose,explain 2>&1 | grep -v -i key | grep "prof-$arm" | awk '{print $1,$2,$8}')
  grep -a 'probe3' $S/side-prof-$arm.log | tail -1 | sed 's/.*probe3: //'
  down
done
