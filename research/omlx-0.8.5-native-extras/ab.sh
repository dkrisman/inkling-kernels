#!/bin/bash
# E103: bpredraft's batched acceptance (E85) and one-split predraft inputs (E87) ported to oMLX 0.8.5's native predraft
# (nativepre.py). Arms, all with production's switches on 0.8.5 (tools/live_env.sh, native predraft on):
#   base  as production;  acc  + INKLING_NATIVE_ACCEPT=1;  both  + INKLING_NATIVE_ACCEPT=1 INKLING_NATIVE_HOST=1
# Side server :8011, fresh data folder per arm-round, arm order rotated over ROUNDS; concurrency 6/8/16/32 x 2 runs.
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-0.8.5-native-extras/ab.sh [ROUNDS]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-3}
B85=$HOME/.local/share/omlx-0.8.5/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  case $((r % 3)) in 1) arms=(base acc both);; 2) arms=(both acc base);; 0) arms=(acc both base);; esac
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$OUT/base-$lab
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    (export OMLX_BIN=$B85; source tools/live_env.sh
     [ $arm != base ] && export INKLING_NATIVE_ACCEPT=1; [ $arm = both ] && export INKLING_NATIVE_HOST=1
     OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$lab.log" 2>&1 &)
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T)"
    timeout 3600 python3 tools/concurrency_bench.py e103-$lab --levels 6,8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}') native: $(grep -a 'native predraft: oMLX' "$OUT/side-$lab.log" | tail -1 | sed 's/.*batched predraft //') | $(grep -a 'batched acceptance:' "$OUT/side-$lab.log" | tail -1 | sed 's/.*acceptance: //') | $(grep -a 'accept kernel misses' "$OUT/side-$lab.log" | tail -1 | sed 's/.*inkling-kernels: //')"
  done
done
