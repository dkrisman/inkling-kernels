#!/bin/bash
# Shared forward (sharedfwd.py) vs separate forwards, 4 requests x 3 rows, on an oMLX install (default 0.8.5).
cd "$(dirname "$0")/../.."
export OMLX_BIN=${OMLX_BIN:-$HOME/src/inkling-research/omlx-085-env/bin/omlx}
source tools/live_env.sh
for br in "4 3" "4 2"; do set -- $br
  env -u PYTHONPATH $OMLX_PY -I tools/fable_bxr.py --b $1 --rows $2 --steps ${STEPS:-60} --modes seq,shared --kernels $LIVE_KERNELS 2>&1 | grep -E "RESULT|Error|visits"
done
