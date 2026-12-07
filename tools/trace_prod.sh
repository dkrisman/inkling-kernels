#!/bin/bash
# trace_prod.sh <label> [env...]: side server on :8011 with the production env (+ probe timeline, PROBE=3 default,
# + extra env), one warm chat round, then a 2.5 s Metal System Trace mid-decode of each prompt.
# PROBE=4 INKLING_PROBE_EVENTS=dir logs host events for tools/gpu_gaps.py $OUT/tr-<label>-<prompt> dir.
BENCH=${INKLING_BENCH:-$(cd "$(dirname "$0")/.." && pwd)/bench}; [ -f "$BENCH/chat_bench.py" ] || BENCH=$(cd "$(dirname "$0")/.." && pwd)/release/bench
S=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-/tmp/inkling-ab}; mkdir -p $OUT
label=$1; shift
W="INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors"
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
env INKLING_DRAFT=fuse,head4,fold8,layers4,accept "$W" INKLING_COPY_K=7 INKLING_MOE_DD=x INKLING_ACCEPT_BLOCK=1 INKLING_OVERLAP_EARLY=1,2 \
  INKLING_PROBE=${PROBE-3} "$@" nohup $S/side.sh loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap > $OUT/side-$label.log 2>&1 &
for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
cd "$BENCH"
M=mlx-community--Inkling-2-Mini-oQ4e-mtp
OMLX_URL=http://127.0.0.1:8011 timeout 600 python3 chat_bench.py $M warm-$label --runs 1 >/dev/null 2>&1
spid=$(lsof -t -iTCP:8011 -sTCP:LISTEN)
for p in code prose explain longctx; do
  (OMLX_URL=http://127.0.0.1:8011 timeout 600 python3 chat_bench.py $M tr-$label --runs 1 --prompts $p --max-tokens 1536 2>&1 \
     | grep -v -i key | grep "tr-$label" >> $OUT/tr-$label.txt) &
  bench=$!
  sleep 2.5
  rm -rf $OUT/tr-$label-$p.trace
  xctrace record --template 'Metal System Trace' --attach $spid --time-limit 2500ms --output $OUT/tr-$label-$p.trace >/dev/null 2>&1
  xctrace export --input $OUT/tr-$label-$p.trace --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]' > $OUT/tr-$label-$p.xml 2>/dev/null
  xctrace export --input $OUT/tr-$label-$p.trace --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-application-command-buffer-submissions"]' \
    > $OUT/tr-$label-$p-metal-application-command-buffer-submissions.xml 2>/dev/null
  wait $bench
done
grep -a "probe3" $OUT/side-$label.log | sed 's/.*WARNING - //' | tail -3
lsof -t -iTCP:8011 -sTCP:LISTEN | xargs -r kill
