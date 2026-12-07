#!/bin/bash
source ~/src/inkling-kernels/tools/live_env.sh
P3=~/.local/share/uv/tools/omlx/bin/python; P4=~/src/inkling-research/omlx-084-env/bin/python
for r in 1 2; do
  echo "0.8.3: $(cd ~/src/inkling-kernels && $P3 -I draft_bench.py --kernels $LIVE_KERNELS --draft $INKLING_DRAFT 2>&1 | grep -v -E 'transformers|installed' | tail -2 | tr '\n' ' ')"
  echo "0.8.4: $(cd ~/src/inkling-research/port-084 && $P4 -I draft_bench.py --kernels $LIVE_KERNELS --draft $INKLING_DRAFT 2>&1 | grep -v -E 'transformers|installed' | tail -2 | tr '\n' ' ')"
done
