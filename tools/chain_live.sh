#!/bin/bash
# chaincost.py under the production environment: in-chain cost of live kernels, warm (dup) and with
# cold weights (cold), in N-row verify blocks.
# usage: chain_live.sh ROWS TARGETS ["ENV=.. ENV=.."] [extra_kernels] [rounds]
#   tools/chain_live.sh 3 projA2,k1g,k2e,sdpad,pr,p1,attnres,lmdown,lmup,epi2,fpA2,fpB,lmhead
# About 1 minute per target and round. Do not run anything else on the GPU meanwhile.
# GPU turn lock for the whole run (tools/gpulock.py; GPULOCK_WHO names you; re-entrant under GPULOCK_HELD)
if [ -z "${GPULOCK_HELD:-}" ]; then exec "$(cd "$(dirname "$0")" && pwd)/gpulock.py" run --who "${GPULOCK_WHO:-unnamed}" --note "$(basename "$0") $*" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
cd "$(dirname "$0")/.."
source tools/live_env.sh
rows=$1; targets=$2; envs=$3; extra=$4; rounds=${5:-3}
env $envs ${OMLX_PY:?source tools/live_env.sh first} -I chaincost.py --rows $rows --rounds $rounds --blocks 60 --targets "$targets" --tiny "" \
  --kernels ${LIVE_KERNELS%,overlap}${extra:+,$extra},overlap 2>&1 | grep -E "^base|us/call|calls per block|Error|error|Traceback" | grep -v transformers
