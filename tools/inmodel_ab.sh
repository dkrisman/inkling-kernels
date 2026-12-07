#!/bin/bash
# In-model A/B: ms per N-row verify block through oMLX's verify wrapper on real text
# (decode_bench.py --rows N --text), production environment (tools/live_env.sh) plus each arm's
# extras, one process per arm and round, arms interleaved. The number to trust for a kernel change.
# usage: [ROWS=3] [STEPS=300] inmodel_ab.sh ROUNDS "label|ENV=.. ENV=..|extra_kernels" ...
#   tools/inmodel_ab.sh 2 "live||" "k2f|INKLING_MOE_K2F=2|"
#   ROWS=4 tools/inmodel_ab.sh 2 "live||" "no-a2|INKLING_PREPROJ_A2=0|"
# ROWS: 2 = a narrowed block, 3 = the plain two-draft block, 4 = a kept-3 block. Run-to-run spread
# is about 0.02 ms, so 0.05 ms differences are real after 2 rounds.
# GPU turn lock for the whole run (tools/gpulock.py; GPULOCK_WHO names you; re-entrant under GPULOCK_HELD)
if [ -z "${GPULOCK_HELD:-}" ]; then exec "$(cd "$(dirname "$0")" && pwd)/gpulock.py" run --who "${GPULOCK_WHO:-unnamed}" --note "$(basename "$0") $*" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
cd "$(dirname "$0")/.."
source tools/live_env.sh
N=${ROWS:-3}; R=$1; shift
for r in $(seq 1 $R); do
  for spec in "$@"; do
    label=${spec%%|*}; rest=${spec#*|}; envs=${rest%%|*}; extra=${rest#*|}
    out=$(env $envs timeout 600 ${OMLX_PY:?source tools/live_env.sh first} -I decode_bench.py --rows $N --text --steps ${STEPS:-300} \
      --kernels ${LIVE_KERNELS%,overlap}${extra:+,$extra},overlap 2>&1 | grep -E "ms\/block|Error|error" | grep -v transformers | sed "s/.*blocks (oMLX verify wrapper)://" | head -3)
    echo "r$r $label: $out"
  done
done
