#!/bin/bash
# The release check's GPU tests from this tree on an oMLX install (default 0.8.5).
cd "$(dirname "$0")/../.."
export OMLX_BIN=${OMLX_BIN:-$HOME/src/inkling-research/omlx-085-env/bin/omlx}
source tools/live_env.sh
for t in ${TESTS:-test_depthgate.py test_head2_redraft.py test_draftshort.py test_batch.py test_draftfuse.py \
         test_draftbatch.py test_draftattn.py test_acceptb.py test_rowsplit.py test_draftvec.py}; do
  echo "-- $t"; env -u PYTHONPATH timeout 900 $OMLX_PY -I tests/$t 2>&1 | grep -v "^\[transformers\]" | tail -4
done
echo "AGXResource $(ioclasscount AGXResource 2>/dev/null | tail -1)"
