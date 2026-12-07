#!/bin/bash
# Verify-block timing (ms/block, real text, 1024 ctx): stock 0.8.3, stock 0.8.4, production kernels on 0.8.3,
# and on 0.8.4 our kernels minus loopmix (broken there) for a first look.
cd "$(dirname "$0")/.." && source ~/src/inkling-kernels/tools/live_env.sh
P3=~/.local/share/uv/tools/omlx/bin/python; P4=~/src/inkling-research/omlx-084-env/bin/python
NL=${LIVE_KERNELS#loopmix,}
for rows in 1 3 4; do
  for spec in "stock-0.8.3|$P3|" "stock-0.8.4|$P4|" "ours-0.8.3|$P3|$LIVE_KERNELS" "ours-noloop-0.8.4|$P4|$NL"; do
    IFS='|' read -r lab py k <<< "$spec"
    out=$(cd ~/src/inkling-kernels && timeout 600 $py -I ~/src/inkling-research/port-084/decode_bench.py --rows $rows --text --steps 200 ${k:+--kernels $k} 2>&1 | grep -E "ms/block|ms/token|tok/s|Error" | grep -v transformers | tail -1)
    echo "rows $rows $lab: $out"
  done
done
