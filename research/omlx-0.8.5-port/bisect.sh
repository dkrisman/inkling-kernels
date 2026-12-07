#!/bin/bash
# Each kernel group alone on oMLX 0.8.5 against stock 0.8.5 (teacher-forced logits, production settings).
cd "$(dirname "$0")/../.."
export OMLX_BIN=${OMLX_BIN:-$HOME/src/inkling-research/omlx-085-env/bin/omlx}
source tools/live_env.sh
for k in ${GROUPS_:-loopmix moe preproj vattn attnres postmix fullproj attnfuse overlap}; do
  printf "%-9s " $k; timeout 900 $OMLX_PY -I tools/check_logits.py --kernels $k --steps 128 2>&1 | grep -E 'patched|Error' | sed 's/patched  vs stock: //' | tail -1
done
