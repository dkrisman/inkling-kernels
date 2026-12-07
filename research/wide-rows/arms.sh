#!/bin/bash
# Block time (chaincost base: synced and pipelined, median of rounds) per arm and row count, interleaved, one GPU turn.
#   GPULOCK_WHO=lead research/wide-rows/arms.sh OUTFILE "ROWS ..." REPEATS "label=ENV=V,ENV=V" ...
#   ARMS_EXTRA=head2: extra kernels installed in every arm; ARMS_ROUNDS (default 3): chaincost rounds per run
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "wide-rows arms" --eta "${GPULOCK_ETA:-20}" -- "$0" "$@"; fi
out=$1; rows=$2; reps=$3; shift 3
[ -e "$out" ] && { echo "$out exists" >&2; exit 1; }
cd $HOME/src/inkling-kernels
for rep in $(seq $reps); do for r in $rows; do for arm in "$@"; do
  label=${arm%%=*}; envs=${arm#*=}; envs=${envs//,/ }
  line=$(tools/chain_live.sh $r attnres "$envs" "${ARMS_EXTRA:-}" ${ARMS_ROUNDS:-3} 2>&1 | grep "^base")
  echo "rows $r rep $rep $label: $line" | tee -a "$out"
done; done; done
echo "AGXResource $(ioclasscount AGXResource 2>/dev/null | tail -1)" | tee -a "$out"
