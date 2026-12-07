#!/bin/bash
# Inkling 2 Small: exactness of the batched pieces on Small's shapes and real experts (E76).
#   GPULOCK_WHO=small research/small/checks.sh OUTDIR
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "small checks $*" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
R=$HOME/src/inkling-kernels; OUT=$1; mkdir -p $OUT; cd $R
source tools/live_env.sh
for v in $(env | grep -o '^INKLING_[A-Z0-9_]*'); do unset $v; done
echo "##### test_batchattn, 48 query heads ($(date +%H:%M:%S))"
TEST_HQ=48 $OMLX_PY -I tests/test_batchattn.py > $OUT/batchattn-hq48.txt 2>&1; tail -8 $OUT/batchattn-hq48.txt
export INKLING_MODEL=Inkling-2-Small-oQ4e
echo "##### test_expsplit on Small's experts ($(date +%H:%M:%S))"
$OMLX_PY -I tests/test_expsplit.py > $OUT/expsplit.txt 2>&1; grep -v transformers $OUT/expsplit.txt | tail -22
echo "##### test_expsplit_fused on Small's experts ($(date +%H:%M:%S))"
$OMLX_PY -I tests/test_expsplit_fused.py > $OUT/expsplit-fused.txt 2>&1; grep -v transformers $OUT/expsplit-fused.txt | tail -8
echo "##### test_expsplit_logits 16 32 ($(date +%H:%M:%S))"
INKLING_EXPERT_SPLITK_MIN=128 INKLING_EXPERT_SPLITK_FUSE=1 TEST_DIR=$OUT/logits $OMLX_PY -I tests/test_expsplit_logits.py 16 32 > $OUT/logits.txt 2>&1
grep -v transformers $OUT/logits.txt | tail -12
echo "AGXResource $(ioclasscount AGXResource | tail -1)"
