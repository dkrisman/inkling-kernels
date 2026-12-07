#!/bin/bash
# E93b: our stack on 0.8.4 at 8 / 16 / 32 requests (the first run's timeline probe broke batched rollback), no probe.
S=$(cd "$(dirname "$0")" && pwd); K=~/src/inkling-kernels
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in 1 2; do
  lab=ours84b-r$r; base=$S/base-$lab
  mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
  stop
  (source $K/tools/live_env.sh; OMLX_BASE="$base" nohup $K/tools/side.sh $LIVE_KERNELS > $S/side-$lab.log 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  echo "##### $lab start $(date +%T) AGX $(ioclasscount AGXResource | awk '{print $NF}')"
  timeout 2400 python3 $K/tools/concurrency_bench.py e93-$lab --levels 1,8,16,32 --rounds 1 --out $S/conc.jsonl 2>&1 | grep -v -i key | grep "n="
  stop
  echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|Error' $S/side-$lab.log) AGX $(ioclasscount AGXResource | awk '{print $NF}')"
done
