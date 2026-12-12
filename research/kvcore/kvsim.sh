#!/bin/bash
# E112: next-token distributions under a quantized KV cache against the unquantized ones, teacher-forced on stored
# text (research/distill/recapture.py on oMLX's own path, no kernels; kvsim.py). First the reference replay "bf16"
# of a subset of the held-out sequences (all long-context ones and SHORT short ones), then one replay per variant
# from it, then research/drafter-085/compare_caps.py: top-1 agreement and total variation against the reference.
#   tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/kvcore/kvsim.sh "kv4 k8v4 aff8"
cd "$(dirname "$0")/../.."; ARMS=${1:-kv4 kv4s k8v4 aff8}
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
D=$HOME/src/inkling-research/distill; O=$D/${KVSIM_OUT:-kvsim-mini}; mkdir -p "$O"
SRC=$D/${KVSIM_SRC:-gen-085h}     # the stored text to replay (a folder of captures; with INKLING_MODEL and KVSIM_OUT)
PY=${OMLX_PY:-$HOME/.local/share/omlx-0.8.5/bin/python}
export INKLING_MODEL=${INKLING_MODEL:-${SIDE_MODEL_PATH:-Inkling-2-Mini-oQ4e-mtp}}
replay() {   # out, src, extra recapture args
  local out=$1 src=$2; shift 2
  for w in 0 1; do
    $PY -I research/distill/recapture.py "$out" "$src" --split heldout --kernels "" --worker $w --workers 2 "$@" >> "$out-w$w.log" 2>&1 &
  done
  wait
}
if [ ! -e "$O/bf16.done" ]; then
  echo "##### reference (bf16 KV, oMLX's path) $(date +%T)"
  replay "$O/bf16" "$SRC" --prefix long ${LONG:+--max-seqs $LONG}
  replay "$O/bf16" "$SRC" --prefix s --max-seqs ${SHORT:-42}
  echo "$(ls "$O/bf16" | grep -c 'npz$') sequences; errors $(grep -a -c -E 'Traceback|GuardTrip' "$O"/bf16-w?.log | paste -sd' ' -)" && touch "$O/bf16.done"
fi
for arm in $ARMS; do
  echo "##### $arm $(date +%T)"
  case $arm in
    same) replay "$O/$arm" "$O/bf16";;                                   # no change (the floor)
    kvt4*:*) t=${arm#*:}; m=${arm%%:*}; arm=$m-$(basename "$t" .json)    # kvt4[+N][@v]:TABLE.json: fitted grids (kvfit.py)
            INKLING_KV_SIM=$m INKLING_KV_TABLE=$t replay "$O/$arm" "$O/bf16";;
    *) INKLING_KV_SIM=$arm replay "$O/$arm" "$O/bf16";;
  esac
  echo "$(ls "$O/$arm" | grep -c 'npz$') sequences; errors $(grep -a -c -E 'Traceback|GuardTrip' "$O/$arm"-w?.log | paste -sd' ' -); AGX $(ioclasscount AGXResource | awk '{print $NF}')"
  $PY -I research/drafter-085/compare_caps.py "$O/$arm" 2>&1 | grep -v transformers
done
echo "##### end $(date +%T)"
