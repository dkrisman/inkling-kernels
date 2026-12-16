#!/bin/bash
# Every tests/test_*.py with production's switches (tools/live_env.sh) and one interpreter ($OMLX_PY, or $1).
# Prints per test: exit status, seconds, name, last line. Tests that need their own switch get it here; the two that
# are tools (they compare settings named on the command line) are listed, not run.
#   tools/gpulock.py run --who lead --note "all tests" --eta 15 -- tests/run_all.sh [python]     (ONLY="test_a test_b": just these)
# OMLX_TREE=dir: oMLX from that source tree instead of the interpreter's own (another release's Python files on the
# interpreter's MLX and compiled kernels); its bytecode goes to OMLX_PYC (default: a folder under $TMPDIR).
# RUN_ALL_SET="A=1 B=2": switches set on top of production's (a switch that is not in production yet).
cd "$(dirname "$0")/.."; source tools/live_env.sh; PY=${1:-$OMLX_PY}
for kv in ${RUN_ALL_SET:-}; do export "$kv"; done
ISO=-I; TREE=()
if [ -n "${OMLX_TREE:-}" ]; then   # -I would drop PYTHONPATH: -P -s keep the rest of it
  ISO="-P -s"; TREE=("PYTHONPATH=$OMLX_TREE" "PYTHONPYCACHEPREFIX=${OMLX_PYC:-${TMPDIR:-/tmp}/run_all-pyc-$$}")
fi
pass=0; fail=0; skip=0
for t in tests/test_*.py; do
  n=$(basename "$t" .py); extra=""
  [ -n "${ONLY:-}" ] && ! [[ " $ONLY " == *" $n "* ]] && continue
  case $n in
    test_env|test_toggle) echo "tool  -   $n | needs arguments (see its docstring)"; skip=$((skip + 1)); continue;;
    test_k2e_w8) extra="INKLING_MOE_K2E_W8=1";;
    # Bit-identity claims that hold for a stated setting, not for production's full set (rare one-ulp flips between
    # the kernels a block's width selects; test_dd's are the fast decode's sum order):
    test_sharedfwd) extra="INKLING_MOE_DD_ROWS=2 INKLING_MOE_DD_MIN=2 INKLING_MOE_DD_K2XMIN=2 INKLING_MOE_K2E_HALF=0";;
    test_dd) extra="-u INKLING_MOE_FAST -u INKLING_MOE_DD_FAST";;
    # Claims about the outlier rule and about oMLX's own batch rollback. Production's INKLING_KV_SPLIT=all makes every
    # batch a PackedBatch; serving trims its rows in oMLX's ragged trim, a step test_rollfast's direct call skips:
    test_kvpack|test_rollfast) extra="INKLING_KV_SPLIT=4096";;
    # an experiment that is not in production, measured against the default kernels without production's switches:
    test_loopfuse) extra=$(env | grep -o -E '^INKLING_[A-Za-z0-9_]*' | sed 's/^/-u /' | tr '\n' ' ');;
  esac
  s=$(date +%s); out=$(env $extra "${TREE[@]}" "$PY" $ISO "$t" 2>&1); rc=$?; e=$(( $(date +%s) - s ))
  last=$(echo "$out" | grep -v '^$' | tail -1 | cut -c1-150)
  case "$out" in *SKIP:*) [ $rc = 0 ] && { skip=$((skip + 1)); echo "skip ${e}s $n | $last"; continue; };; esac
  [ $rc = 0 ] && pass=$((pass + 1)) || fail=$((fail + 1))
  echo "rc=$rc ${e}s $n | $last"
done
echo "##### $pass passed, $fail failed, $skip skipped or tools ($(env "${TREE[@]}" "$PY" $ISO -c 'import omlx; print(omlx.__version__, omlx.__file__)' 2>/dev/null))"
