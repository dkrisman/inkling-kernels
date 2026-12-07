#!/bin/bash
cd ~/src/inkling-research/port-084 && source ~/src/inkling-kernels/tools/live_env.sh
P3=~/.local/share/uv/tools/omlx/bin/python; P4=~/src/inkling-research/omlx-084-env/bin/python
for ctx in 16384 65536; do
  for spec in "ours-0.8.3|$P3|$HOME/src/inkling-kernels|$LIVE_KERNELS" "ours-0.8.4|$P4|$HOME/src/inkling-research/port-084|$LIVE_KERNELS" "stock-0.8.4|$P4|$HOME/src/inkling-research/port-084|"; do
    IFS='|' read -r lab py repo k <<< "$spec"
    out=$(cd $repo && timeout 900 $py -I decode_bench.py --rows 3 --ctx $ctx --steps 60 ${k:+--kernels $k} 2>&1 | grep -E "ms/block|Error|error" | grep -v transformers | tail -1)
    echo "ctx $ctx $lab: $out"
  done
done
