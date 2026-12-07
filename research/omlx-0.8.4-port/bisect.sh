#!/bin/bash
cd "$(dirname "$0")/.." && source ~/src/inkling-kernels/tools/live_env.sh
P4=~/src/inkling-research/omlx-084-env/bin/python
for k in loopmix moe preproj vattn attnres postmix fullproj attnfuse overlap; do
  printf "%-9s " $k; $P4 -I check_logits.py --kernels $k --steps 128 2>&1 | grep 'patched' | sed 's/patched  vs stock: //'
done
