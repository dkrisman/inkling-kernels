#!/bin/bash
# E111: one drafter training run with the cycle-weighted loss, from production's checkpoint (E51).
#   weights  cyclesim.py per-anchor acceptances of E51 on the short training sequences of gen and gen-b (-> $W/w-*/)
#   train    train_long.py as E51 was trained (Markov head frozen, QAT, loss 0.85 TV / 0.10 KL / 0.15 calibration,
#            lr 1.5e-5, 48 anchors), the TV term of short sequences weighted by cycles saved (cycweights.py); the
#            long-context and code-edit sets train unweighted so the checkpoint keeps what E51 gained there
#   screen   cyclesim.py on the held-out sets: the new checkpoint against E51, per cycle
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/drafter-085/train.sh weights|train|screen [args]
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; STEP=${1:?weights|train|screen}; shift
source tools/live_env.sh >/dev/null
D=$HOME/src/inkling-research/distill; W=${W:-$OUT}
E51=$HOME/models-intuit/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors
clean() { grep --line-buffered -v -i -E 'warn|key' | sed -l "s|$HOME|~|g"; }
case $STEP in
weights)
  for spec in gen:0 gen-b:1000; do
    echo "##### ${spec%%:*} $(date +%T)"
    $OMLX_PY -I research/drafter-085/cyclesim.py $D/${spec%%:*} --split train --max-prompt 1024 --max-seqs ${spec##*:} \
      --cache $W/w-${spec%%:*} --ckpt e51=$E51 2>&1 | clean
  done ;;
train)   # [extra train_long.py args, e.g. --steps 20 --eval-every 20 --eval-seqs 4]
  $OMLX_PY -I research/distill/train_long.py --data $D/gen:2,$D/gen-b:2,$D/gen-long-084:3,$D/gen-code-084 \
    --cycle-weights $W/w-gen/dense-e51.npz,$W/w-gen-b/dense-e51.npz --init $E51 --loss 0.85,0.10,0.15 \
    --steps 10000 --eval-every 1000 --out $OUT/train "$@" 2>&1 | clean ;;
screen)  # NAME=CKPT ...: each against E51 on gen-085h (short + long context), gen-long-084 and gen-code-084 held-out
  for set in gen-085h gen-long-084 gen-code-084; do
    echo "##### $set $(date +%T)"
    $OMLX_PY -I research/drafter-085/cyclesim.py $D/$set --cache $OUT/screen-$set --ckpt e51=$E51 "$@" 2>&1 | clean
  done ;;
esac
echo "##### end $(date +%T)"
