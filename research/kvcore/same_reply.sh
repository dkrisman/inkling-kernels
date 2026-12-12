#!/bin/bash
# kvcore: same_reply.py on three side servers in a row (:8011) that share one prompt cache: is the reply to a fixed
# prompt at temperature 0 the same after a restart? STOCK=1: oMLX without this repo's kernels and switches.
# UNSET=VAR,...: production's switches without these. NOBURST=1: only the requests alone.
#   OUT=dir tools/gpulock.py run --who lead --note "same reply" --eta 6 -- research/small/memguard.sh -- research/kvcore/same_reply.sh
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; base=$OUT/base
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/" || exit 1
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
start() {
  stop
  (if [ "${STOCK:-}" = 1 ]; then LIVE_KERNELS=""; else source tools/live_env.sh; export INKLING_DSPARK_LONG_WEIGHTS=; for v in ${UNSET//,/ }; do unset $v; done; fi
   OMLX_BASE="$base" nohup tools/side.sh "$LIVE_KERNELS" > "$OUT/side-$1.log" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
}
for n in 1 2 3; do start $n; python3 research/kvcore/same_reply.py "${MODEL:-${SIDE_MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}}" "server $n" 2>&1 | grep -v -i key; done
stop; rm -rf "$base/cache"; echo "load $(uptime | sed 's/.*averages: //')"
