#!/bin/bash
# Side server: oMLX 0.8.4 + the port branch's hook with production settings; a few requests; log checks.
R=~/src/inkling-research/port-084; S=$R/port; source ~/src/inkling-kernels/tools/live_env.sh
for arm in slice native; do
  [ $arm = native ] && unset INKLING_CONC
  env OMLX_BIN=~/src/inkling-research/omlx-084-env/bin/omlx SIDE_REPO=$R OMLX_BASE=~/src/inkling-research/omlx-base-e48a \
    nohup $R/tools/side.sh "$LIVE_KERNELS" > $S/side-smoke-$arm.log 2>&1 &
  for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  echo "##### $arm"
  (cd bench && OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp p84-$arm --runs 1 2>&1 | grep -v -i key | grep "p84-$arm" | awk '{print $1,$2,$5,$8}')
  python3 ~/src/inkling-kernels/tools/concurrency_bench.py p84-$arm --levels 1,2,4 --rounds 1
  pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3
  echo "errors: $(grep -a -c -E 'Traceback|Error' $S/side-smoke-$arm.log)"
  grep -a -E 'inkling-kernels: (depth gate|two-stage|conc|per-request|installed|draft)' $S/side-smoke-$arm.log | sed 's/.*inkling-kernels: //' | sort | uniq -c | head -20 | cut -c1-150
done
echo "AGXResource $(ioclasscount AGXResource)"
