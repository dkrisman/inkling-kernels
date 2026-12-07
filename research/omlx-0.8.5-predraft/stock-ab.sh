#!/bin/bash
# E99: stock oMLX 0.8.5 vs stock 0.8.5 with only the batched predraft gate removed (stocklift/), production's settings
# (MTP fixed depth 2, 32 concurrent), side server :8011, fresh data folder per arm-round, arms alternated over ROUNDS;
# concurrency 8/16/32 x 2 runs. Then tests/test_nativepre.py with the drafter left stock (no INKLING_DRAFT* patches).
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/omlx-0.8.5-predraft/stock-ab.sh [ROUNDS]
cd "$(dirname "$0")/../.."; T=$(pwd); OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ROUNDS=${1:-2}
B85=$HOME/.local/share/omlx-0.8.5/bin/omlx
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for r in $(seq 1 $ROUNDS); do
  arms=(stock lifted); [ $((r % 2)) = 0 ] && arms=(lifted stock)
  for arm in "${arms[@]}"; do
    lab=$arm-r$r; base=$OUT/base-$lab
    mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/"
    stop
    if [ $arm = lifted ]; then pp=$T/research/omlx-0.8.5-predraft/stocklift; else pp=; fi
    env -u PYTHONPATH ${pp:+PYTHONPATH=$pp} nohup $B85 serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 --base-path "$base" > "$OUT/side-$lab.log" 2>&1 &
    for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    echo "##### $lab start $(date +%T) $(grep -a 'E99 stocklift' "$OUT/side-$lab.log")"
    timeout 3600 python3 tools/concurrency_bench.py e99-$lab --levels 8,16,32 --rounds 2 --out "$OUT/conc.jsonl" 2>&1 | grep -v -i key | grep "n="
    stop
    echo "##### $lab end $(date +%T) errors $(grep -a -c -E 'Traceback|ERROR' "$OUT/side-$lab.log") hook $(grep -a -c 'inkling-kernels: ' "$OUT/side-$lab.log") AGX $(ioclasscount AGXResource | awk '{print $NF}')"
  done
done
echo "##### test_nativepre, stock drafter"
(source tools/live_env.sh; unset INKLING_DRAFT INKLING_DRAFT_VEC INKLING_DRAFT_ATTN; env -u PYTHONPATH $OMLX_PY -I tests/test_nativepre.py 2>&1 | grep -v "^\[transformers\]" | tail -2)
