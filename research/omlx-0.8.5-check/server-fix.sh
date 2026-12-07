#!/bin/bash
# E93b: stock 0.8.5 vs 0.8.5 + one-scatter ragged write, side server, 8/16/32 requests, 2 rounds interleaved.
S=$(cd "$(dirname "$0")" && pwd); K=~/src/inkling-kernels; B85=~/src/inkling-research/omlx-085-env/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in 1 2; do
  arms=(s85 fix85); [ $r = 2 ] && arms=(fix85 s85)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$S/base-b-$lab
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    if [ $arm = fix85 ]; then pp=$S/fixhook; else pp=; fi
    env -u PYTHONPATH ${pp:+PYTHONPATH=$pp} nohup $B85 serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path "$base" > $S/side-b-$lab.log 2>&1 &
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    timeout 2400 python3 $K/tools/concurrency_bench.py e93b-$lab --levels 8,16,32 --rounds 1 --out $S/conc-b.jsonl 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab errors $(grep -a -c -E 'Traceback|Error' $S/side-b-$lab.log) fix-line $(grep -a -c 'E93b fix' $S/side-b-$lab.log) AGX $(ioclasscount AGXResource | awk '{print $NF}')"
  done
done
