#!/bin/bash
# gate_ab.sh [ROUNDS]: untraced side-server A/B (:8011 only) of the depth gate against the production
# env, with the probe3 timeline (sync-to-sync ms) and chat tok/s per prompt, like tools/ab_host.sh.
# Loads depthgate.py from this patch directory through PYTHONPATH (gatehook/sitecustomize.py runs the
# repo's hook first); the repo and ~/.omlx settings are not changed. Extra variants: VARIANTS="name:ENV=V+ENV2=V ..."
# ARMS="base: other:ENV=V" replaces the default arms (base, gate). PROBE=3 adds the probe3 timeline, but it counts the gate's mid-forward score read as a sync, so its
# numbers are not comparable across arms; judge on tok/s and on ms per cycle from the MTP log lines.
BENCH=${INKLING_BENCH:-$(cd "$(dirname "$0")/.." && pwd)/bench}; [ -f "$BENCH/chat_bench.py" ] || BENCH=$(cd "$(dirname "$0")/.." && pwd)/release/bench
P=$(cd "$(dirname "$0")/.." && pwd); OUT=${OUT:-/tmp/inkling-ab-gate}; mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
W="INKLING_DSPARK_WEIGHTS=Inkling-2-Mini=$HOME/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors"
rounds=${1:-3}
for r in $(seq 1 "$rounds"); do
  specs=("base:" "gate:INKLING_GATE=1"); [ -n "${ARMS:-}" ] && specs=($ARMS); specs+=(${VARIANTS:-})
  for spec in "${specs[@]}"; do
    name=${spec%%:*}; envs=${spec#*:}; envs=${envs//+/ }; label=$name-r$r
    pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
    env PYTHONPATH="$P/gatehook:${INKLING_REPO:-$P}/omlx_hook" \
      INKLING_KERNELS=loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap \
      INKLING_DRAFT=fuse,head4,fold8,layers4,accept "$W" INKLING_COPY_K=7 INKLING_MOE_DD=x INKLING_ACCEPT_BLOCK=1 \
      INKLING_OVERLAP_EARLY=1,2 MLX_MAX_OPS_PER_BUFFER=1000 MLX_MAX_MB_PER_BUFFER=4000 ${PROBE:+INKLING_PROBE=$PROBE} $envs \
      nohup omlx serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470 > "$OUT/side-$label.log" 2>&1 &
    for i in $(seq 1 90); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
    (cd "$BENCH" && OMLX_URL=http://127.0.0.1:8011 timeout 1500 python3 chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp "$label" --runs "${RUNS:-3}" 2>&1 \
       | grep -v -i key | grep "$label" > "$OUT/res-$label.txt")
    echo "$label: $(awk '$8+0>0 {s[$2]+=$8; n[$2]++; t+=$8; c++} END {for (k in s) printf "%s %.1f ", k, s[k]/n[k]; printf "mean %.1f", t/c}' "$OUT/res-$label.txt") | $(grep -a 'probe3' "$OUT/side-$label.log" | tail -1 | sed 's/.*probe3: //')"
    grep -a "depth gate\|forced" "$OUT/side-$label.log" | sed 's/.*WARNING - //' | tail -2
  done
done
lsof -t -iTCP:8011 -sTCP:LISTEN | xargs -r kill
