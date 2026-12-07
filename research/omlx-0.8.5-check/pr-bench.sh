#!/bin/bash
# oMLX PR numbers: main (8b153658) vs main + one-scatter ragged write, same editable install, cache.py swapped per arm.
# Offline batched forward (fwd_host.py 8 16 32) then side server 8/16/32 requests; 2 rounds, arm order alternated.
S=$(cd "$(dirname "$0")" && pwd); K=~/src/inkling-kernels; R=~/src/omlx-pr; V=~/src/inkling-research/omlx-pr-env
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
use() { cp "$S/cache-$1.py" "$R/omlx/patches/inkling2/cache.py"; find "$R/omlx/patches/inkling2/__pycache__" -name 'cache.*.pyc' -delete 2>/dev/null; }
for r in 1 2; do
  arms=(main fix); [ $r = 2 ] && arms=(fix main)
  for arm in "${arms[@]}"; do
    stop; use $arm
    echo "##### fwd $arm-r$r"
    env -u PYTHONPATH LIVE_KERNELS= timeout 900 $V/bin/python -I $K/research/batched/fwd_host.py 8 16 32 2>&1 | grep requests
  done
  for arm in "${arms[@]}"; do
    stop; use $arm; base=$S/base-pr-$arm-r$r
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    env -u PYTHONPATH nohup $V/bin/omlx serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path "$base" > $S/side-pr-$arm-r$r.log 2>&1 &
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    timeout 2400 python3 $K/tools/concurrency_bench.py pr-$arm-r$r --levels 8,16,32 --rounds 1 --out $S/conc-pr.jsonl 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### server $arm-r$r errors $(grep -a -c -E 'Traceback|Error' $S/side-pr-$arm-r$r.log) AGX $(ioclasscount AGXResource | awk '{print $NF}')"
  done
done
use fix
