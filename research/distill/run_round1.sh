#!/bin/bash
# Distillation round 1 (research/distill/PLAN.md): finish generation, D2 baseline, D3 training.
# Every job settles MLX's buffer pool and stops itself if the system-wide GPU resource count passes
# INKLING_GPU_GUARD (gpuguard.py, NOTES E31: four unguarded generation workers hung the GPU on 29 Nov).
set -u
cd "$(dirname "$0")/../.."
D=${DISTILL_DIR:-~/src/inkling-research/distill}
PY=~/.local/share/uv/tools/omlx/bin/python
WORKERS=${WORKERS:-2}
STEPS=${STEPS:-12000}
source tools/live_env.sh
echo "$(date +%T) generation: $(ls $D/gen/*.npz | wc -l) sequences present; $WORKERS workers"
for w in $(seq 0 $((WORKERS - 1))); do
  $PY -I research/distill/gen_capture.py $D/prompts-final.json $D/gen --worker $w --workers $WORKERS \
      --max-new 1024 > $D/gen-run-w$w.log 2>&1 &
done
wait
echo "$(date +%T) generation done: $(ls $D/gen/*.npz | wc -l) sequences"
grep -h GuardTrip $D/gen-run-w*.log && exit 1
$PY -I research/distill/eval_accept.py $D/gen --split heldout --anchors 64 2>&1 | grep -v -i warn > $D/d2-baseline.txt
echo "$(date +%T) D2 baseline:"; cat $D/d2-baseline.txt
$PY -I research/distill/train.py $D/gen $D/train-r1 --steps $STEPS --lr 1e-5 --eval-every 1000 --eval-seqs 40 \
    > $D/train-r1.out 2>&1
echo "$(date +%T) training done:"; grep -E 'held-out|GuardTrip' $D/train-r1.out | tail -5
