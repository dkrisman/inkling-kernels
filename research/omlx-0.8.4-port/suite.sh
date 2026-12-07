#!/bin/bash
# Exactness suite on oMLX 0.8.4 (port branch), production settings.
cd "$(dirname "$0")/.." && source ~/src/inkling-kernels/tools/live_env.sh
P4=~/src/inkling-research/omlx-084-env/bin/python
run() { echo "=== $*"; timeout 900 "$@" 2>&1 | grep -v -E 'installed|transformers|^\s*$' | tail -${TAILN:-4}; }
run $P4 -I test_attnfuse.py
run $P4 -I test_k1n.py
run $P4 -I test_k2c.py
TAILN=6 run $P4 -I test_depthgate.py 1024 30
TAILN=8 run $P4 -I test_head2.py 30
run $P4 -I test_batch.py
run $P4 -I test_env.py "" "INKLING_ATTNFUSE_EPI2_SP=0 INKLING_MOE_K1G_V2=0 INKLING_MOE_K2E_V3=0" 1024 10
