#!/bin/bash
# kvcore M0: the remaining simulations, one GPU-lock turn per arm so other GPU jobs (M1's tests) can take turns.
#   research/kvcore/m0.sh short     per-visit sensitivity, rotation, tail sizes, the fitted grid with a tail (kvsim.sh)
#   research/kvcore/m0.sh recall    recall of planted codes at 400k and 880k tokens per profile (needle_sim.sh)
#   research/kvcore/m0.sh base      NVFP4 and the fitted grid on the public Inkling 2 Mini (the HF cache copy)
# Logs and results: ~/src/inkling-research/kvcore-m0/
cd "$(dirname "$0")/../.."; R=$HOME/src/inkling-research/kvcore-m0; mkdir -p "$R"
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
T=${KVFIT_TABLE:-$HOME/src/inkling-research/distill/kvfit/table-mse.json}
turn() { local note=$1; shift; tools/gpulock.py run --who lead --note "$note" --eta 30 -- research/small/memguard.sh -- "$@"; }
case ${1:?short|recall|base} in
  short)
    for arm in ${ARMS:-kv4@0 kv4@1 kv4@2 kv4@3 kv4@4 kv4@5 kv4@6 kv4@7 kvr4 kv4+64 kv4+256 kv4+1024 kvt4+256:$T}; do
      turn "kvcore M0 simulation $arm" research/kvcore/kvsim.sh "$arm" >> "$R/short.log" 2>&1
    done;;
  recall)
    for arm in ${ARMS:-none kv4 k8v4 kvf8}; do
      OUT=$R/recall NEEDLE_ARGS="${NEEDLE_ARGS:---tokens 400000,880000 --rounds 3,2 --max-tokens 1500}" \
        turn "kvcore M0 recall at 400k and 880k tokens, $arm" research/kvcore/needle_sim.sh "$arm" >> "$R/recall.log" 2>&1
    done;;
  base)
    export INKLING_MODEL=Inkling-2-Mini-oQ4e-mtp KVSIM_OUT=kvsim-base   # the HF cache copy
    for arm in ${ARMS:-kv4 kvt4:$T}; do
      turn "kvcore M0 simulation on the original Mini, $arm" research/kvcore/kvsim.sh "$arm" >> "$R/base.log" 2>&1
    done;;
esac
echo "##### m0 $1 done $(date +%T)" >> "$R/$1.log"
