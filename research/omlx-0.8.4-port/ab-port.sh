#!/bin/bash
# Port vs production: prefill check on three servers, then an interleaved chat A/B (0.8.3 + main repo vs
# 0.8.4 + port branch), each arm in its own data folder.
R=~/src/inkling-research/port-084; source ~/src/inkling-kernels/tools/live_env.sh
B3=~/src/inkling-research/omlx-base-e45a; B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx
up() { for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && return; sleep 2; done; }
down() { pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
echo "##### prefill, uncached 11k prompt"
env OMLX_BASE=$B3 nohup $R/tools/side.sh "$LIVE_KERNELS" > $R/port/side-pf-prod.log 2>&1 & up
python3 $R/tools/prefill_bench.py prod-0.8.3 --n 3; down
env OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4 nohup $R/tools/side.sh "$LIVE_KERNELS" > $R/port/side-pf-port.log 2>&1 & up
python3 $R/tools/prefill_bench.py port-0.8.4 --n 3; down
env -u PYTHONPATH nohup $O4 serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path $B4 > $R/port/side-pf-stock.log 2>&1 & up
python3 $R/tools/prefill_bench.py stock-0.8.4 --n 3; down
echo "##### chat A/B"
OUT=~/src/inkling-research/ab-port084-chat ROTATE=1 RUNS=2 $R/tools/ab_host.sh 4 "prod:OMLX_BASE=$B3" "port:OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4"
