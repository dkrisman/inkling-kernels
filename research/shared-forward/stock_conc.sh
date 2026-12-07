#!/bin/bash
# Stock oMLX 0.8.4 (hook off: INKLING_KERNELS empty) on a side server with its own data folder, concurrency levels.
#   GPULOCK_WHO=lead research/shared-forward/stock_conc.sh OUTDIR [LEVELS] [ROUNDS]
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "stock concurrency" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
S=$HOME/src/inkling-kernels/tools; OUT=$1; LEVELS=${2:-2,4,8,16}; ROUNDS=${3:-2}; mkdir -p $OUT
source $S/live_env.sh
# stock: every INKLING_* switch off (an empty INKLING_KERNELS alone still leaves the drafter, acceptance, gate,
# head and concurrency modules on: they read their own variables)
for v in $(env | grep -o '^INKLING_[A-Z0-9_]*'); do unset $v; done
stop() { pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 2; }
stop
nohup $S/side.sh "" > $OUT/side-stock.log 2>&1 &
for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
python3 $S/concurrency_bench.py stock084 --levels $LEVELS --rounds $ROUNDS 2>&1 | grep -v -i key
echo "hook lines in log (expect 0): $(grep -c 'inkling-kernels:' $OUT/side-stock.log)"
stop
echo "AGXResource $(ioclasscount AGXResource 2>/dev/null | tail -1)"
