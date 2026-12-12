#!/bin/bash
# kvcore M1, gate 3: teacher-forced replay on the real PackedKV cache (replay.py) against the bf16 reference replay
# that research/kvcore/kvsim.sh made, then compare_caps.py (top-1 agreement, total variation).
# KERNELS=kvattn with MIRROR 0 runs the completion's attention over the records in place (kvattn.py).
# PLAIN=1 KERNELS=kvpack: plain caches from the model, packed in place by kvpack.py as on a server (M4).
# Arms: FORMAT[/PACK_MIN[/TAIL[/MIRROR]]], e.g. "nvfp4 fp8:nvfp4 nvfp4/32768 nvfp4/0/256/0". MAXSEQS=n: fewer sequences.
#   tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/kvcore/m1_replay.sh "nvfp4 balanced"
cd "$(dirname "$0")/../.."; ARMS=${1:?arms}
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
D=$HOME/src/inkling-research/distill; O=$D/${KVSIM_OUT:-kvsim-mini}
PY=${OMLX_PY:-$HOME/.local/share/omlx-0.8.5/bin/python}
export INKLING_MODEL=${INKLING_MODEL:-${SIDE_MODEL_PATH:-Inkling-2-Mini-oQ4e-mtp}}
[ -e "$O/bf16.done" ] || { echo "no reference replay in $O (run kvsim.sh first)"; exit 1; }
for arm in $ARMS; do
  IFS=/ read -r fmt pmin tail mir <<< "$arm"
  name=pk-${fmt/:/_}-${pmin:-0}-${tail:-256}; [ "${mir:-1}" = 0 ] && name=$name-storage
  [ -n "${KERNELS:-}" ] && name=$name-${KERNELS//,/+}       # KERNELS=kvattn: attention over the records in place (M2)
  [ -n "${TAG:-}" ] && name=$name-$TAG                      # a second run of the same arm
  echo "##### $arm -> $name $(date +%T)"
  script=research/kvcore/replay.py; [ -n "${PLAIN:-}" ] && script=research/distill/recapture.py
  for w in 0 1; do
    INKLING_KV_FORMAT=$fmt INKLING_KV_PACK_MIN=${pmin:-0} INKLING_KV_TAIL=${tail:-256} INKLING_KV_MIRROR=${mir:-1} \
      $PY -I $script "$O/$name" "$O/bf16" --split heldout --kernels "${KERNELS:-}" --worker $w --workers 2 \
      ${MAXSEQS:+--max-seqs $MAXSEQS} >> "$O/$name-w$w.log" 2>&1 &
  done
  wait
  echo "$(ls "$O/$name" | grep -c 'npz$') sequences; errors $(grep -a -c -E 'Traceback|GuardTrip' "$O/$name"-w?.log | paste -sd' ' -); AGX $(ioclasscount AGXResource | awk '{print $NF}'); $(grep -a -h 'completion tok/s' "$O/$name"-w0.log | tail -1 | grep -o '[0-9]* completion tok/s')"
  $PY -I research/drafter-085/compare_caps.py "$O/$name" 2>&1 | grep -v transformers
done
echo "##### end $(date +%T)"
