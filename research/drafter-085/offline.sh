#!/bin/bash
# E109: offline acceptance (research/distill/eval_accept.py, held-out) of Intuit's drafter and E51 on the same sequences
# as captured on oMLX 0.8.3 (gen) and as re-captured on 0.8.5 (gen-085h): does the stack change move the offline scores?
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/drafter-085/offline.sh [MAXSEQS]
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; N=${1:-0}; D=$HOME/src/inkling-research/distill
source tools/live_env.sh >/dev/null
I=$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors; E=$HOME/models-intuit/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors
for set in gen gen-085h; do
  echo "##### $set $(date +%T)"
  $OMLX_PY -I research/distill/eval_accept.py $D/$set --split heldout --anchors 64 --max-seqs $N --ckpt $I $E 2>&1 \
    | grep -v -i -E 'warn|key' | tee "$OUT/offline-$set-n$N.txt" | sed "s|$HOME|~|"
done
echo "##### end $(date +%T)"
