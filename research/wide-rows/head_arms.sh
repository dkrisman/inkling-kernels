#!/bin/bash
# In-chain LM head cost with the two-stage head on wide blocks (E58), one GPU turn.
#   GPULOCK_WHO=lead research/wide-rows/head_arms.sh OUTFILE ["ROWS ..."] ["CHUNK ..."] [ROUNDS]
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "wide-rows head arms" --eta "${GPULOCK_ETA:-20}" -- "$0" "$@"; fi
out=$1; rows=${2:-"4 8 12 16"}; chunks=${3:-"4 8"}; rounds=${4:-2}
[ -e "$out" ] && { echo "$out exists" >&2; exit 1; }
cd $HOME/src/inkling-kernels
for r in $rows; do
  for c in $chunks; do
    echo "=== rows $r head2 chunk $c" | tee -a "$out"
    tools/chain_live.sh $r lmhead "INKLING_HEAD2_ROWS=16 INKLING_HEAD2_CHUNK=$c" head2 $rounds 2>&1 | tee -a "$out"
  done
done
echo "AGXResource $(ioclasscount AGXResource 2>/dev/null | tail -1)" | tee -a "$out"
