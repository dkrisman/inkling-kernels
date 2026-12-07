#!/bin/bash
# E54 stress: join at 11k context, and 6/8 concurrent requests; lanes:2 (production) vs cycles:4:2
S=$HOME/src/inkling-kernels/tools; OUT=$HOME/src/inkling-research/conc-cycles-4; mkdir -p $OUT
W=$HOME/src/inkling-research/cycles-wt
source $S/live_env.sh
stop() { pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 2; }
for spec in "lanes2:INKLING_CONC=lanes:2" "cyc42:SIDE_REPO=$W INKLING_CONC=cycles:4:2"; do
  name=${spec%%:*}; envs=${spec#*:}; stop; echo "##### $name"
  env $envs nohup $S/side.sh "$LIVE_KERNELS" > $OUT/side-$name.log 2>&1 &
  for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  python3 $S/join_bench.py $name --rounds 2 2>&1 | grep -v -i key
  python3 $S/concurrency_bench.py $name --levels 6,8 --rounds 2 2>&1 | grep -v -i key
  grep -c "Traceback\|no Stream" $OUT/side-$name.log
done
stop
