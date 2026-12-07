#!/bin/bash
# Uncached 11k prefill on 0.8.4 + port hook with kernel groups removed one at a time.
R=~/src/inkling-research/port-084; S=$R/port; source ~/src/inkling-kernels/tools/live_env.sh
B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx
up() { for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && return; sleep 2; done; }
down() { pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
ALL=$LIVE_KERNELS
for spec in "no-loopmix|${ALL/loopmix,/}" "no-moe|${ALL/moe,/}" "no-preproj,fullproj|$(echo $ALL | sed 's/preproj,//; s/fullproj,//')" "no-postmix,attnres|$(echo $ALL | sed 's/postmix,//; s/attnres,//')" "no-attnfuse|${ALL/attnfuse,/}" "no-vattn|${ALL/vattn,/}"; do
  lab=${spec%%|*}; ks=${spec#*|}
  env OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4 nohup $R/tools/side.sh "$ks" > $S/side-pfb.log 2>&1 & up
  python3 $R/tools/prefill_bench.py "$lab" --n 2 | tail -1
  down
done
