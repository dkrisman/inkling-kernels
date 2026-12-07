#!/bin/bash
# E104: the hook with production's switches on oMLX main (~/src/omlx-main-base on PYTHONPATH, main env), side server
# :8011, fresh data folder: install lines, one single-request chat (code prompt), one round at 8 and 32 requests.
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-main-hook/smoke.sh
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; M=mlx-community--Inkling-2-Mini-oQ4e-mtp
BM=$HOME/src/inkling-research/omlx-main-env/bin/omlx; MAIN=$HOME/src/omlx-main-base
export INKLING_BENCH=${INKLING_BENCH:-bench}
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
base=$OUT/base-smoke; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
stop
(export OMLX_BIN=$BM; source tools/live_env.sh; SIDE_PYPATH=$MAIN OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-smoke.log" 2>&1 &)
for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
echo "##### health $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8011/health) $(date +%T)"
(cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 900 python3 chat_bench.py $M e104-smoke --runs 1 --prompts code 2>&1 | grep -v -i key | grep e104-smoke)
timeout 1800 python3 tools/concurrency_bench.py e104-smoke --levels 8,32 --rounds 1 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
echo "##### omlx from: $(grep -a -m1 -o "$MAIN[^ ]*" "$OUT/side-smoke.log" | head -1)"
echo "##### hook lines:"; grep -a 'inkling-kernels' "$OUT/side-smoke.log" | grep -a -v -E 'request:|gatemix|drafter route|depth gate \(|accept kernel misses' | sed -E 's/^.*inkling-kernels:? //' | sort | uniq -c | cut -c1-200
stop
echo "##### end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-smoke.log") AGX $(ioclasscount AGXResource | awk '{print $NF}')"
grep -a -m5 -A12 'Traceback' "$OUT/side-smoke.log" | head -60
