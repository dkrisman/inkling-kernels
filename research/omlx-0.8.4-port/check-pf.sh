#!/bin/bash
# After the loop-weight and prefill changes: logits vs stock 0.8.4, block timing, then prefill on a side server.
R=~/src/inkling-research/port-084; S=$R/port; cd $R && source ~/src/inkling-kernels/tools/live_env.sh
P4=~/src/inkling-research/omlx-084-env/bin/python; B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx
echo "logits: $($P4 -I check_logits.py --kernels $LIVE_KERNELS --steps 128 2>&1 | grep patched)"
for rows in 3 4; do echo "rows $rows: $($P4 -I decode_bench.py --rows $rows --text --steps 200 --kernels $LIVE_KERNELS 2>&1 | grep ms/block)"; done
env OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4 nohup $R/tools/side.sh "$LIVE_KERNELS" > $S/side-pf2.log 2>&1 &
for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
python3 $R/tools/prefill_bench.py port-fixed --n 3
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
echo "errors: $(grep -a -c -E 'Traceback|Error' $S/side-pf2.log)"
