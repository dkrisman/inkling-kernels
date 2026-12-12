#!/bin/bash
# E112: needle.py (recall of planted facts from ~100k tokens) under a simulated quantized KV cache, on a side
# server (:8011) running oMLX's own path: the hook is loaded with no kernels and no switches except INKLING_KV_SIM
# (kvsim.py modes; "none" for the unquantized reference). One fresh server per arm.
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/kvcore/needle_sim.sh "none kv4 k8v4"
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ARMS=${1:-none kv4}
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
export INKLING_BENCH=${INKLING_BENCH:-bench}; U=${MODEL:-${SIDE_MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}}; export SIDE_MODEL=$U
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for arm in $ARMS; do
  base=$OUT/base-$arm; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/" || exit 1
  stop
  (source tools/live_env.sh
   for v in $(env | grep -o '^INKLING_[A-Z0-9_]*' | grep -v INKLING_BENCH); do unset $v; done
   [ "$arm" != none ] && export INKLING_KV_SIM=$arm
   OMLX_BASE="$base" nohup tools/side.sh "" > "$OUT/side-$arm.log" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  echo "##### $arm $(date +%T) $(grep -a -o 'simulated KV quantization.*' "$OUT/side-$arm.log" | head -1)"
  python3 research/kvcore/needle.py $U ${NEEDLE_ARGS:---tokens 100000 --rounds 3} 2>&1 | grep -v -i key | sed 's/^/  /'
  stop; rm -rf "$base/cache"
  echo "  errors $(grep -a -c -E 'Traceback| ERROR ' "$OUT/side-$arm.log")"
  grep -a -E " ERROR " "$OUT/side-$arm.log" | sed -E 's/^[0-9-]+ [0-9:,]+ - //' | cut -c1-180 | sort | uniq -c | head -3 | sed 's/^/    /'
done
echo "##### end $(date +%T)"
