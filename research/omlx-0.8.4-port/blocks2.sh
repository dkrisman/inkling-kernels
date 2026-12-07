#!/bin/bash
cd "$(dirname "$0")/.." && source ~/src/inkling-kernels/tools/live_env.sh
P3=~/.local/share/uv/tools/omlx/bin/python; P4=~/src/inkling-research/omlx-084-env/bin/python
for rows in 1 3 4; do
  for spec in "ours-0.8.3|$P3|$HOME/src/inkling-kernels" "ours-0.8.4|$P4|$HOME/src/inkling-research/port-084" "stock-0.8.4|$P4|"; do
    IFS='|' read -r lab py repo <<< "$spec"
    if [ -n "$repo" ]; then out=$(cd $repo && timeout 600 $py -I decode_bench.py --rows $rows --text --steps 200 --kernels $LIVE_KERNELS 2>&1 | grep -E "ms/block|ms/step|Error" | tail -1)
    else out=$(cd ~/src/inkling-research/port-084 && timeout 600 $py -I decode_bench.py --rows $rows --text --steps 200 2>&1 | grep -E "ms/block|ms/step|Error" | tail -1); fi
    echo "rows $rows $lab: $out"
  done
done
