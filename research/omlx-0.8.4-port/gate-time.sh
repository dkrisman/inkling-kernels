#!/bin/bash
source ~/src/inkling-kernels/tools/live_env.sh
P3=~/.local/share/uv/tools/omlx/bin/python; P4=~/src/inkling-research/omlx-084-env/bin/python
for r in 1 2; do
  echo "0.8.3: $(cd ~/src/inkling-kernels && $P3 -I test_depthgate.py --time 2>&1 | grep -E 'wide|gated' | tr '\n' ' ' | cut -c1-300)"
  echo "0.8.4: $(cd ~/src/inkling-research/port-084 && $P4 -I test_depthgate.py --time 2>&1 | grep -E 'wide|gated' | tr '\n' ' ' | cut -c1-300)"
done
