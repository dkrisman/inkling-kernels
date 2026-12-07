#!/bin/bash
# Shared-forward cost table on today's stack (fable_bxr.py modes), one GPU turn.
#   GPULOCK_WHO=lead research/shared-forward/cost.sh OUTFILE
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "shared-forward cost table" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
cd $HOME/src/inkling-kernels && source tools/live_env.sh
for br in "2 1" "4 1" "8 1" "2 2" "2 3" "4 2" "4 3" "3 3"; do
  set -- $br
  modes=seq,batch,wide; [ $2 -ge 2 ] && modes=$modes,thr
  $OMLX_PY -I tools/fable_bxr.py --b $1 --rows $2 --steps ${STEPS:-100} --modes $modes --kernels $LIVE_KERNELS 2>&1 | grep -E "RESULT|Error|Traceback"
done
for w in 1 2 3 4 6 8 12 16; do   # one sequence, w consecutive rows: the row-count cost curve
  $OMLX_PY -I tools/fable_bxr.py --b 1 --rows $w --steps ${STEPS:-100} --modes wide1 --kernels $LIVE_KERNELS 2>&1 | grep -E "RESULT|Error"
done
echo "AGXResource $(ioclasscount AGXResource 2>/dev/null | tail -1)"
