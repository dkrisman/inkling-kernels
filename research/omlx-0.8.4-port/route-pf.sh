#!/bin/bash
R=~/src/inkling-research/port-084; S=$R/port; source ~/src/inkling-kernels/tools/live_env.sh
B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx
for arm in "route,ourprefill|INKLING_ATTNRES_STOCK_PREFILL=0" "noroute,ourprefill|INKLING_ATTNRES_STOCK_PREFILL=0 INKLING_DSPARK_LONG_WEIGHTS="; do
  lab=${arm%%|*}; envs=${arm#*|}
  env $envs OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4 nohup $R/tools/side.sh "$LIVE_KERNELS" > $S/side-rpf.log 2>&1 &
  for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  echo "$lab: $(cd bench && OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp rpf --runs 1 --prompts longctx --temperature 0 2>&1 | grep -v -i key | grep rpf | awk '{print $8}') tok/s, $(grep -a 'MTP\[' $S/side-rpf.log | grep 'tokens=1024' | grep -o 'tok/cycle=[0-9.]*')"
  pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 2
done
