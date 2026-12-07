#!/bin/bash
# inmodel_fable.sh: the repo's tools/inmodel_ab.sh run from a kernel tree of your choice
# (FABLE_REPO, default the scratch clone), so patched kernels can be A/B'd behind their switches.
# usage: [ROWS=3] [STEPS=300] [CTX=1024] inmodel_fable.sh ROUNDS "label|ENV=.. ENV=..|extra_kernels" ...
S=$(cd "$(dirname "$0")/.." && pwd)
REPO=${FABLE_REPO:-$S/kernels}
source $HOME/src/inkling-kernels/tools/live_env.sh
cd $REPO
N=${ROWS:-3}; R=$1; shift
for r in $(seq 1 $R); do
  for spec in "$@"; do
    label=${spec%%|*}; rest=${spec#*|}; envs=${rest%%|*}; extra=${rest#*|}
    out=$(env $envs timeout 600 $HOME/.local/share/uv/tools/omlx/bin/python -I decode_bench.py --rows $N --text --steps ${STEPS:-300} --ctx ${CTX:-1024} \
      --kernels ${LIVE_KERNELS%,overlap}${extra:+,$extra},overlap 2>&1 | grep -E "ms\/block|Error|error" | grep -v transformers | sed "s/.*blocks (oMLX verify wrapper)://" | head -3)
    echo "r$r $label: $out"
  done
done
