#!/bin/bash
cd "$(dirname "$0")/../.."
export OMLX_BIN=${OMLX_BIN:-$HOME/src/inkling-research/omlx-085-env/bin/omlx}
source tools/live_env.sh
timeout 900 $OMLX_PY -I tools/check_logits.py --kernels $LIVE_KERNELS --steps 256 2>&1 | grep -E "patched|prefill|Error" | tail -3
