#!/bin/bash
# Distillation round 2 (research/distill/PLAN.md): wait for the second generation pass (gen-b), train
# on both passes with the TV loss through the production quantization, score checkpoints offline on
# the round-1 held-out set (the same 385 sequences as every earlier result).
set -u
cd "$(dirname "$0")/../.."
D=${DISTILL_DIR:-~/src/inkling-research/distill}
PY=~/.local/share/uv/tools/omlx/bin/python
STEPS=${STEPS:-24000}
while pgrep -f "gen_capture.py.*gen-b" >/dev/null; do sleep 30; done
echo "$(date +%T) pass 2: $(ls $D/gen-b/*.npz | wc -l) sequences"
grep -h GuardTrip $D/gen-b-w*.log && exit 1
source tools/live_env.sh
$PY -I research/distill/train.py $D/gen,$D/gen-b $D/train-r4 --loss tv --qat --steps $STEPS --lr 1e-5 \
    --eval-every 2000 --eval-seqs 40 --eval-dir $D/gen > $D/train-r4.out 2>&1
echo "$(date +%T) training done:"; grep -E 'held-out|GuardTrip|Traceback' $D/train-r4.out | tail -4
$PY -I research/distill/eval_accept.py $D/gen --split heldout --anchors 64 \
    --ckpt $D/train-r4/step-$((STEPS / 3))/mtp.safetensors $D/train-r4/step-$((2 * STEPS / 3))/mtp.safetensors \
           $D/train-r4/step-$STEPS/mtp.safetensors 2>&1 | grep -v -i -E 'warn|transformers' | tee $D/d2-r4.txt
