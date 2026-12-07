#!/bin/bash
# In-chain cost of each verify-block piece at several row counts (chaincost.py under the live env), one GPU turn.
#   GPULOCK_WHO=lead research/wide-rows/profile.sh OUTFILE ["ROWS ..."] [TARGETS] [ROUNDS] ["ENV=V ..."]
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "wide-rows profile" --eta "${GPULOCK_ETA:-15}" -- "$0" "$@"; fi
out=$1; rows=${2:-"4 6 8 12 16"}
targets=${3:-projA2,fpA2,fpB,sdpad,vfull,attnres,p1,pr,lmdown,mixmsg,oproj,output,fec,ddk1,ddk2x,lmhead}
rounds=${4:-2}; envs=$5
[ -e "$out" ] && { echo "$out exists" >&2; exit 1; }
cd $HOME/src/inkling-kernels
for r in $rows; do
  echo "=== rows $r ${envs:+($envs)}" | tee -a "$out"
  tools/chain_live.sh $r "$targets" "$envs" '' $rounds 2>&1 | tee -a "$out"
done
echo "AGXResource $(ioclasscount AGXResource 2>/dev/null | tail -1)" | tee -a "$out"
