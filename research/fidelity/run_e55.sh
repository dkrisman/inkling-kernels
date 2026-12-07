#!/bin/bash
# E55: multilingual teacher-forced logits on oMLX 0.8.4 (production stack vs stock 0.8.4, with stock's own
# batched-vs-step floor), plus optional extra variants.
#   GPULOCK_WHO=lead research/fidelity/run_e55.sh OUTDIR "zh ja ..." [--also 'label=kernels|ENV=V' ...]
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "multilingual logits $1 $2" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
R=$HOME/src/inkling-kernels; OUT=$1; LANGS=$2; shift 2
mkdir -p "$OUT"; cd $R && source tools/live_env.sh
for lang in $LANGS; do
  pr=$(python3 -c "import json,sys; print(json.load(open('research/fidelity/langs.json'))[sys.argv[1]]['prompt'])" $lang)
  tx=$(python3 -c "import json,sys; print(json.load(open('research/fidelity/langs.json'))[sys.argv[1]]['text'])" $lang)
  echo "== $lang"
  $OMLX_PY -I tools/check_logits.py --kernels $LIVE_KERNELS --steps ${STEPS:-400} --prompt "$pr" --seq-text "$tx" \
    --out "$OUT/$lang" --spikes ${SPIKES:-3} "$@" 2>&1 | grep -v "^\[transformers\]"
done
echo "AGXResource $(ioclasscount AGXResource 2>/dev/null | tail -1)"
