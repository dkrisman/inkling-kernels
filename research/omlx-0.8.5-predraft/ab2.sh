#!/bin/bash
# E97b: our batched predraft (bpredraft: our _advance_group with the predraft, batched acceptance E85 and host diet E87)
# vs oMLX 0.8.5's native one with its gate lifted (probe3/, INKLING_CONC_BATCH_PREDRAFT unset), every other launcher switch
# the same, oMLX 0.8.5, side server :8011, fresh data folder per arm-round, arms alternated over ROUNDS. Both arms
# load a probe: probe3/ (gate lifted, counts) in the native arm, probe/ in ours. Each arm-round: concurrency 6/8/16/32, 2 runs each.
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-0.8.5-predraft/ab.sh [ROUNDS]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-3}
B85=$HOME/.local/share/omlx-0.8.5/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  arms=(ours native); [ $((r % 2)) = 0 ] && arms=(native ours)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$OUT/base-$lab
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    (export OMLX_BIN=$B85; source tools/live_env.sh; [ $arm = native ] && unset INKLING_CONC_BATCH_PREDRAFT
     SIDE_PYPATH=$T/research/omlx-0.8.5-predraft/$([ $arm = native ] && echo probe3 || echo probe) OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &)
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T)"
    timeout 3600 python3 tools/concurrency_bench.py e97b-$lab --levels 6,8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') predraft-lines: $(grep -a -c 'batched predraft:' "$OUT/side-$lab.log") probe3: $(grep -a 'E97 probe3: native predraft {' "$OUT/side-$lab.log" | tail -1 | sed 's/.*predraft //')"
  done
done
