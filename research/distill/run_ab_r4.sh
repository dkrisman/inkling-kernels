#!/bin/bash
# Live A/B for distillation round 2 (research/distill/PLAN.md): production (Intuit drafter, lpq 2.78/2.23)
# vs the round-2 drafter (train-r4 step 24000) with its refit gate (results/gate-fit-r4.txt), on a side
# oMLX (:8011, tools/ab_host.sh). Chat, edit and the code suite (the ship bar: code speed cannot drop).
set -u
cd "$(dirname "$0")/../.."
R=~/src/inkling-research
W=$R/distill/train-r4/step-24000/mtp.safetensors
NEW="r4fit:INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$W INKLING_GATE_HMAX=2.629 INKLING_GATE_H3MAX=1.869"
OUT=$R/ab-distill-r4-code ROTATE=1 RUNS=2 CB_ARGS="--prompts codesuite" tools/ab_host.sh 8 "intuit:" "$NEW"
OUT=$R/ab-distill-r4 ROTATE=1 RUNS=2 tools/ab_host.sh 6 "intuit:" "$NEW"
OUT=$R/ab-distill-r4-edit ROTATE=1 RUNS=2 CB_ARGS="--prompts edit --max-tokens 4096" tools/ab_host.sh 4 "intuit:" "$NEW"
for o in ab-distill-r4-code ab-distill-r4 ab-distill-r4-edit; do
  ~/.local/share/uv/tools/omlx/bin/python -I tools/ab_analyze.py $R/$o intuit 2>&1 | grep -v -i key > research/distill/results/$o.txt
done
