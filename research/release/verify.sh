#!/bin/bash
# Verify a built release tree on its own: a side server on :8011 started by the tree's launcher (fresh data
# folder, production's settings), which modules it imports, the hook's install line, a short chat bench
# with the tree's bench, and the GPU tests run from inside the tree.
#   GPULOCK_WHO=lead research/release/verify.sh TREE OUTDIR
# OMLX_BIN: the oMLX to verify on (default production's, 0.8.5; ~/.local/share/omlx-0.8.4/bin/omlx for 0.8.4).
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "release verify $1" --eta "${GPULOCK_ETA:-20}" -- "$0" "$@"; fi
set -u
B=${OMLX_BIN:-$HOME/.local/share/omlx-0.8.5/bin/omlx}
T=$(cd "$1" && pwd); OUT=$2; mkdir -p "$OUT"; [ -z "$(ls -A "$OUT")" ] || { echo "$OUT not empty"; exit 1; }
BASE=$OUT/omlx-base; mkdir -p -m 700 "$BASE" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$BASE/"
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && { echo "port 8011 busy"; exit 1; }
cd /tmp   # nothing from the lab repo on sys.path
env -i HOME="$HOME" PATH="/usr/bin:/bin:/usr/sbin:/sbin" OMLX_BIN="$B" \
  PORT=8011 PYTHONPROFILEIMPORTTIME=1 nohup "$T/examples/omlx-inkling.sh" --base-path "$BASE" --memory-guard-gb 470 \
  > "$OUT/server.log" 2>&1 &
for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
(cd "$T/bench" && OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp rel-verify --runs 2 \
  --prompts code,prose,explain,longctx 2>&1 | grep -v -i key | grep -E "rel-verify|Error|Traceback") | tee "$OUT/bench.txt"
(cd "$T" && python3 tools/concurrency_bench.py rel-verify --levels 16 --rounds 1 --url http://127.0.0.1:8011 \
  --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep -E "n=|Error|Traceback") | tee -a "$OUT/bench.txt"   # batched path
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
echo "== hook lines"; grep -a "inkling" "$OUT/server.log" | grep -v "import time" | grep -i -E "install|disabled|conc cycles: [0-9] lanes|drafter|batched|split-K|fused 8-bit|error" | head -30
echo "== modules imported from the tree"
mods=$(cd "$T" && ls *.py omlx_hook/*.py | xargs -n1 basename | sed 's/\.py$//' | sort -u)
for m in $mods; do grep -a -q -E "\| +$m$" "$OUT/server.log" && echo -n "$m "; done; echo
echo "== errors: $(grep -a -c -E 'Traceback|ERROR' "$OUT/server.log")"
echo "== tests from the tree"
cd "$T"; P=$(dirname "$B")/python
for t in test_depthgate.py test_head2_redraft.py test_draftshort.py test_batch.py test_draftfuse.py \
         test_draftbatch.py test_draftattn.py test_acceptb.py test_rowsplit.py test_draftvec.py test_prefillbuf.py \
         test_model_kw.py test_packfill.py test_packfill_sched.py test_joinfast.py test_joindirect.py test_threadcache.py test_joinsettle.py \
         test_nativemixed.py test_draftmixed.py test_startdirect.py; do
  echo "-- $t"; (OMLX_BIN=$B; source tools/live_env.sh; env -u PYTHONPATH $P -I tests/$t 2>&1 | grep -v "^\[transformers\]" | tail -3)
done
echo "AGXResource $(ioclasscount AGXResource 2>/dev/null | tail -1)"
