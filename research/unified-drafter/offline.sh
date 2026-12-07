#!/bin/bash
# E107: the E51 checkpoint (long_trunk.safetensors: E51's draft layers, Intuit's Markov head; a complete drafter
# checkpoint) against Intuit's, offline acceptance as production runs the drafter (research/distill/eval_accept.py),
# held-out sequences: the short mix (gen: 385, captured on 0.8.3), long prompts and code edits (0.8.4 recaptures).
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/unified-drafter/offline.sh [MAXSEQS]
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; N=${1:-0}; D=$HOME/src/inkling-research/distill
source tools/live_env.sh >/dev/null
I=$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors; E=$HOME/models-intuit/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors
for set in gen gen-long-084 gen-code-084; do
  echo "##### $set $(date +%T)"
  $OMLX_PY -I research/distill/eval_accept.py $D/$set --split heldout --anchors 64 --max-seqs $N --ckpt $I $E 2>&1 \
    | grep -v -i -E 'warn|key' | tee "$OUT/offline-$set-n$N.txt" | sed "s|$HOME|~|"
done
echo "##### end $(date +%T)"
