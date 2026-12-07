#!/bin/bash
# capture_depth3.sh [CAPDIR]: depth-3 replay capture on a side oMLX (:8011) with the production env.
# Nothing in the repository or ~/.omlx is changed: the patched replaycap.py is picked up
# from this directory through PYTHONPATH (it sits ahead of the repo root that sitecustomize appends),
# and draft depth 3 is forced in the side process only (INKLING_REPLAY_DEPTH). Port 8000 is never used.
# Optional: RUNS, EDIT_RUNS, PROMPTS=code,prose, MAX_TOKENS; HID=6,12,.. (mid-verify rows, replaycap.py); SFX=1 (suffix-mixing fields, replaycap.py); SHORTLIST=a.npy,b.npy (tools/make_shortlist.py) adds drafter-shortlist overlaps (CTX=1: also united with each request's history); MASS=1 PROMPT_FILE=tools/vocab_prompts.json sums target probability mass for fitting a shortlist (no per-cycle records).
# DSPARK_WEIGHTS=path/mtp.safetensors captures with another drafter checkpoint (default: the Intuit one production runs).
# The live drafter shortlist is on (DRAFT_SHORTLIST=other.npy to change it; the wave-alpha captures predate it).
# The verify kernels are on; the two-stage head (INKLING_HEAD2) is off, so the captured target rows are the exact head's.
# The capture is slow (several syncs and vocabulary sorts per row): expect well under 20 tok/s.
# GPU turn lock for the whole run (tools/gpulock.py; GPULOCK_WHO names you; re-entrant under GPULOCK_HELD)
if [ -z "${GPULOCK_HELD:-}" ]; then exec "$(cd "$(dirname "$0")" && pwd)/gpulock.py" run --who "${GPULOCK_WHO:-unnamed}" --note "$(basename "$0") $*" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
set -u
P=$(cd "$(dirname "$0")/.." && pwd)                      # the patch directory
CAP=${1:-/tmp/inkling-research/cap-depth3-$(date +%m%d-%H%M)}
mkdir -p "$CAP"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
env PYTHONPATH="${INKLING_REPO:-$P}/omlx_hook:$P" \
  INKLING_KERNELS=loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap \
  INKLING_DRAFT=fuse,head4,fold8,layers4,accept \
  INKLING_DSPARK_WEIGHTS="Inkling-2-Mini=${DSPARK_WEIGHTS:-$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors}" \
  INKLING_COPY_K=7 INKLING_MOE_DD=x INKLING_ACCEPT_BLOCK=1 INKLING_OVERLAP_EARLY=1,2 \
  MLX_MAX_OPS_PER_BUFFER=1000 MLX_MAX_MB_PER_BUFFER=4000 \
  INKLING_REPLAY_CAP="$CAP" INKLING_REPLAY_KMAX=3 INKLING_REPLAY_DEPTH=3 \
  ${SHORTLIST:+INKLING_REPLAY_SHORTLIST="$SHORTLIST"} ${SFX:+INKLING_REPLAY_SFX=1} ${HID:+INKLING_REPLAY_HID="$HID"} \
  ${CTX:+INKLING_REPLAY_SHORTLIST_CTX=1} ${MASS:+INKLING_REPLAY_MASS=1} \
  INKLING_DRAFT_SHORTLIST="${DRAFT_SHORTLIST:-${INKLING_REPO:-$P}/data/draft-shortlist-32768.npy}" \
  INKLING_POSTMIX_OPROJ=1 INKLING_POSTMIX_PR_BF16=1 INKLING_MOE_K2E_HALF=4 INKLING_HOST_DIET=1 INKLING_LAYER0_FUSE=1 \
  INKLING_ATTNFUSE_ATTN=omlx INKLING_VATTN_ATTN=omlx INKLING_MOE_FAST=1 INKLING_MOE_DD_FAST=1 \
  INKLING_PREPROJ_A2=1 INKLING_FULLPROJ_A2=3 INKLING_MOE_K1N=1 INKLING_MOE_K1G=2 \
  nohup omlx serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 > "$CAP/side.log" 2>&1 &
for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
OMLX_URL=http://127.0.0.1:8011 python3 "$P/tools/replay_drive.py" "$CAP" --runs "${RUNS:-6}" --edit-runs "${EDIT_RUNS:-2}" ${PROMPTS:+--prompts "$PROMPTS"} ${MAX_TOKENS:+--max-tokens "$MAX_TOKENS"} ${PROMPT_FILE:+--prompt-file "$PROMPT_FILE"} 2>&1 | grep -v -i key
echo "--- side server log (must show: replay capture active, forces draft depth 3, kernels installed)"
grep -a "replay capture\|installed on\|fused DSpark" "$CAP/side.log" | sed 's/.*WARNING - //' | sort | uniq -c
lsof -t -iTCP:8011 -sTCP:LISTEN | xargs -r kill
echo "capture in $CAP ($(ls "$CAP" | grep -c '^cap_') chunks)"
echo "next: $OMLX_PY -I $P/tools/gate_sim.py $CAP"
