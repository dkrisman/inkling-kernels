#!/bin/bash
# E98: the switch in the full configuration. Production's launcher switches on oMLX 0.8.5 (bpredraft) vs the same plus
# INKLING_NATIVE_PREDRAFT=1 (nativepre.py: oMLX's own batched predraft, gate lifted; bpredraft then not installed). No
# probes. Side server :8011, fresh data folder per arm-round, arms alternated over ROUNDS; concurrency 6/8/16/32, 2 runs.
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-0.8.5-predraft/ab3.sh [ROUNDS]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-3}
B85=$HOME/.local/share/omlx-0.8.5/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  arms=(ours native); [ $((r % 2)) = 0 ] && arms=(native ours)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$OUT/base-$lab
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    (export OMLX_BIN=$B85; source tools/live_env.sh; [ $arm = native ] && export INKLING_NATIVE_PREDRAFT=1
     OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &)
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T)"
    timeout 3600 python3 tools/concurrency_bench.py e98-$lab --levels 6,8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') bpredraft-lines $(grep -a -c 'batched predraft:' "$OUT/side-$lab.log") native-lines $(grep -a -c 'native predraft: oMLX' "$OUT/side-$lab.log")"
  done
done
