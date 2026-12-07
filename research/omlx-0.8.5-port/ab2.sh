#!/bin/bash
# 2 concurrent requests only, more samples: this tree on 0.8.4 vs 0.8.5, 2 servers per arm interleaved, 6 rounds each.
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"
B84=$HOME/.local/share/omlx-0.8.4/bin/omlx; B85=$HOME/src/inkling-research/omlx-085-env/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in 1 2; do
  arms=(v84 v85); [ $r = 2 ] && arms=(v85 v84)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; bin=$B84; [ $arm = v85 ] && bin=$B85
    stop
    (export OMLX_BIN=$bin; source tools/live_env.sh; nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &)
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    timeout 1800 python3 tools/concurrency_bench.py p85b-$lab --levels 2 --rounds 6 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log")"
  done
done
