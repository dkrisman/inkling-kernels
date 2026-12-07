#!/bin/bash
# trace_blocks.sh OUTDIR [ROWS] [SECONDS]: Metal System Trace of tests/block_modes.py (synced,
# prebuilt and pipelined N-row verify blocks at the production settings), then
# analysis/trace_blocks.py: GPU busy time per block in each mode. No server; one GPU job.
S=$(cd "$(dirname "$0")/.." && pwd); OUT=${1:?outdir}; ROWS=${2:-3}; SEC=${3:-3}
mkdir -p $OUT
source $HOME/src/inkling-kernels/tools/live_env.sh
PY=$HOME/.local/share/uv/tools/omlx/bin/python
( cd $HOME/src/inkling-kernels && $PY -I $S/tests/block_modes.py --rows $ROWS --seconds $SEC --wait 7 --out $OUT > $OUT/modes.out 2>&1 ) &
for i in $(seq 1 120); do grep -q "ready; waiting" $OUT/modes.out 2>/dev/null && break; sleep 1; done
pid=$(sed -n 's/^pid \([0-9]*\) ready.*/\1/p' $OUT/modes.out)
[ -n "$pid" ] || { echo "block_modes did not start"; cat $OUT/modes.out | tail -5; exit 1; }
rm -rf $OUT/blocks.trace
xctrace record --template 'Metal System Trace' --attach $pid --time-limit $((3 * SEC + 9))s --output $OUT/blocks.trace >/dev/null 2>&1
wait
xctrace export --input $OUT/blocks.trace --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]' > $OUT/blocks.xml 2>/dev/null
grep -v transformers $OUT/modes.out | grep -E "rows:|Error|Traceback"
$PY -I $S/analysis/trace_blocks.py $OUT
