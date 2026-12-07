#!/bin/bash
S=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-/tmp/inkling-ab}; mkdir -p $OUT; D=fuse,head4,fold8,layers4,accept
# Chat A/B on a side oMLX (:8011): 3 interleaved rounds of base vs on. Edit the run lines per experiment.
# Results: $OUT/res-<label>.txt (default /tmp/inkling-ab). Uses bench/chat_bench.py (side_run.sh).
K=loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap
# production's drafter weights (draftw.py); drop this to A/B against the bundled drafter
W="INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors"
run() { label=$1; shift; RUNS=3 $S/side_run.sh $K $label INKLING_DRAFT=$D "$W" "$@" > $OUT/res-$label.txt 2>&1
  m=$(awk '$2!="" && $8+0>0 {s[$2]+=$8; n[$2]++} END {t=0; c=0; for (k in s) {printf "%s %.1f ", k, s[k]/n[k]; t+=s[k]/n[k]; c++}; printf "| mean %.1f", t/c}' $OUT/res-$label.txt)
  echo "$label: $m"; }
for r in 1 2 3; do run k2e-base-r$r INKLING_MOE_K2E_O=0 INKLING_MOE_K2C_GROUP=0; run k2e-on-r$r INKLING_MOE_K2E_O=8; done
lsof -t -iTCP:8011 -sTCP:LISTEN | xargs -r kill
