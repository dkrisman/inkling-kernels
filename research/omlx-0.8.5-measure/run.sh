#!/bin/bash
# E105: the release README's 0.8.4-only figures re-measured on oMLX 0.8.5 with production's switches (tools/live_env.sh).
#   1. verify forward, 3-row block, stock vs hook (decode_bench.py --rows 3 --text; E38)
#   2. single-request cycle, synced parts (side server, INKLING_PROBE=1; chat_bench code/prose/explain x 2)
#   3. batched step, synced phases (side server, INKLING_PROBE=5; concurrency 8/16/32 x 2)
#   4. fidelity, full stack vs stock, teacher-forced on stock's greedy output (tools/check_logits.py; E37)
#   5. fidelity, 9 languages of human-written text (research/fidelity/run_e55.sh; E55)
#   6. batched path, each switch vs oMLX's batched forward vs each request alone (tests/test_expsplit_logits.py, 18
#      blocks, 16 and 32 requests; E70, E78, E79, E87)
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-0.8.5-measure/run.sh [parts]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; PARTS=${1:-123456}; M=mlx-community--Inkling-2-Mini-oQ4e-mtp
export INKLING_BENCH=${INKLING_BENCH:-bench}
source tools/live_env.sh >/dev/null
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
side() {   # label, probe mode
  local base=$OUT/base-$1; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
  stop; (INKLING_PROBE=$2 OMLX_BASE="$base" nohup tools/side.sh $LIVE_KERNELS > "$OUT/side-$1.log" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
}
case $PARTS in *1*)
  echo "##### 1 verify forward $(date +%T)"
  echo "stock: $($OMLX_PY -I decode_bench.py --rows 3 --text 2>&1 | grep -a 'ms/block' | tail -1)"
  echo "hook:  $($OMLX_PY -I decode_bench.py --rows 3 --text --kernels $LIVE_KERNELS 2>&1 | grep -a 'ms/block' | tail -1)";; esac
case $PARTS in *2*)
  echo "##### 2 single-request cycle $(date +%T)"; side single 1
  (cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 1800 python3 chat_bench.py $M e105-single --runs 2 --prompts code,prose,explain 2>&1 | grep -v -i key | grep "e105-single ")
  stop; grep -a -E 'probe|MTP\[' "$OUT/side-single.log" | grep -a -v -i key | sed -E 's/^.*(inkling-kernels: |batch_generator - INFO - \[-\] - )//' | grep -a -E 'probe|tok/cycle' | tail -12 | cut -c1-260;; esac
case $PARTS in *3*)
  echo "##### 3 batched step $(date +%T)"; side batched 5
  timeout 3600 python3 tools/concurrency_bench.py e105-probe --levels 8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
  stop; grep -a -E 'batched step probe|accept kernel misses' "$OUT/side-batched.log" | sed -E 's/^.*inkling-kernels: //' | cut -c1-300
  echo "errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-batched.log")";; esac
case $PARTS in *4*)
  echo "##### 4 fidelity, full stack $(date +%T)"
  $OMLX_PY -I tools/check_logits.py --kernels $LIVE_KERNELS --out "$OUT/fid-full" 2>&1 | grep -a 'vs stock';; esac
case $PARTS in *5*)
  echo "##### 5 fidelity, 9 languages $(date +%T)"
  GPULOCK_HELD=1 research/fidelity/run_e55.sh "$OUT/fid-lang" "zh ja ko es de ru ar hi en" 2>&1 | grep -a -E '^==|vs stock';; esac
case $PARTS in *6*)
  echo "##### 6 batched path $(date +%T)"
  for sw in INKLING_EXPERT_SPLITK INKLING_ROWMM_SPLITK INKLING_PROJ_FUSE INKLING_ROWMM_KERNEL INKLING_PROJ_WIDE=48; do
    echo "== $sw"
    TEST_SWITCH=$sw TEST_STEPS=18 TEST_DIR="$OUT/bx-${sw%%=*}" $OMLX_PY -I tests/test_expsplit_logits.py 16 32 2>&1 | grep -a -E 'requests x|~|PASS|FAIL'
  done;; esac
echo "##### end $(date +%T) AGX $(ioclasscount AGXResource | awk '{print $NF}')"
