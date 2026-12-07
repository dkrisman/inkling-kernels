#!/bin/bash
# E107: is E51's trunk still ahead of Intuit's on long prompts on oMLX 0.8.5? Single requests, long prompts only
# (the ~11k-token chat prompt and the edit task, 4,096 new tokens each), three arms rotated (tools/ab_host.sh):
#   intuit  Intuit's drafter, no routing;  prod  production (Intuit + E51 routed at 1,024+);  uni  E51 as the only drafter
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/unified-drafter/ab-long.sh [ROUNDS]
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"
export INKLING_BENCH=${INKLING_BENCH:-bench}
E=$HOME/models-intuit/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors
I=$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors   # arms set explicitly: since E108 live_env.sh is the single-drafter setup
ROTATE=1 RUNS=2 CB_ARGS="--prompts longctx,edit --max-tokens 4096" tools/ab_host.sh ${1:-6} \
  "intuit:INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$I INKLING_DSPARK_LONG_WEIGHTS=" \
  "prod:INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$I INKLING_DSPARK_LONG_WEIGHTS=1024:$E" \
  "uni:INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$E INKLING_DSPARK_LONG_WEIGHTS="
echo "##### end $(date +%T)"
