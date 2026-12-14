#!/bin/bash
# kvcore: soak test (soak.py) on a side server (:8011) with production's kernels and switches
# (tools/live_env.sh), in three phases on one prompt cache, the server restarted between them:
#   1  P1 minutes: the conversations start and grow, short requests alongside
#   2  P2 minutes: after a restart: every conversation's next turn restores from the SSD cache
#   3  P3 minutes: after a restart with the cache capped at CAP_PCT % of what the folder holds: eviction while in use
# SET=VAR=VAL,... adds switches; UNSET=VAR,... drops some. SCALE=0.2 P1=2 P2=2 P3=2: a smoke run.
# MODEL=name: that model alone on the server. Without it the model of tools/lab_env.sh where that file exists (the
#   author's machine), else mlx-community--Inkling-2-Mini-oQ4e-mtp. The first line of the output names the model.
# BURSTS=20: every 20 s a burst of two to six uncached prompts of 150-700 tokens started together (soak.py --bursts).
#   OUT=dir tools/gpulock.py run --who lead --note soak --eta 70 -- research/small/memguard.sh -- research/kvcore/soak.sh
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
U=${MODEL:-${SIDE_MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}}; export SIDE_MODEL=$U; base=$OUT/base
mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/" || exit 1
# MODEL given: the server loads that model alone (tools/side_only.py, as research/upstream-prs/prcmp.sh does)
[ -n "${MODEL:-}" ] && { OMLX_MODEL_DIR=$(python3 tools/side_only.py "$base" "$U") && export OMLX_MODEL_DIR || exit 1; }
echo "##### model $U${MODEL:+ (alone)}"
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
start() {
  stop
  (source tools/live_env.sh; export INKLING_DSPARK_LONG_WEIGHTS=
   for v in ${UNSET//,/ }; do unset $v; done
   for kv in ${SET//,/ }; do export "$kv"; done
   OMLX_BASE="$base" nohup tools/side.sh "$LIVE_KERNELS" > "$OUT/side-$1.log" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
}
disk() { echo "  cache folder $(du -sk "$base/cache" 2>/dev/null | awk '{printf "%.2f GB", $1/2^20}'); sliding-window snapshots $(find "$base/cache/_gdn_sidecars" -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ') files"; }
logs() {    # what the server's log says about a phase
  local f=$OUT/side-$1.log
  echo "  server log: errors $(grep -a -c -E 'Traceback| ERROR ' "$f"), warnings $(grep -a -c ' WARNING ' "$f"); requests packed $(grep -a -c 'kvpack: packing a request' "$f"); storetail: $(grep -a -o '[0-9]* stores moved so far' "$f" | tail -1 | grep . || echo "0 stores moved") (it logs the first three and every 200th)"
  echo "  $(grep -a -o 'snapthin: [0-9]* stores so far.*' "$f" | tail -1 | cut -c1-220)"
  echo "  $(grep -a -o 'SSD cache scan complete.*' "$f" | head -1 | cut -c1-200)"
  grep -a -E " ERROR |Traceback" -A3 "$f" | sed -E 's/^[0-9-]+ [0-9:,]+ - //' | cut -c1-220 | sort | uniq -c | sort -rn | head -6 | sed 's/^/    /'
  grep -a ' WARNING ' "$f" | grep -v -E 'inkling-kernels: (snapthin|storetail|kvpack|DSpark|drafter)' | sed -E 's/^[0-9-]+ [0-9:,]+ - //; s/[0-9a-f]{8}-[0-9a-f-]{27}/<id>/g; s/[0-9]+/N/g' | cut -c1-200 | sort | uniq -c | sort -rn | head -8 | sed 's/^/    warning /'
}
phase() {   # number, minutes
  echo "##### phase $1 ($2 min) $(date +%T); host load $(uptime | sed 's/.*averages: //')"
  python3 research/kvcore/soak.py $U --out "$OUT/soak.jsonl" --state "$OUT/state.json" --cache "$base/cache" --phase $1 --minutes $2 --scale ${SCALE:-1} ${BURSTS:+--bursts $BURSTS} 2>&1 | grep -v -i key | sed 's/^/  /'
  stop; disk; logs $1
}
start 1; phase 1 ${P1:-20}
[ "${P2:-15}" != 0 ] && { start 2; phase 2 ${P2:-15}; }     # P2=0: no second phase
kb=$(du -sk "$base/cache" | awk '{print $1}'); cap=$(( kb * ${CAP_PCT:-60} / 100 / 1024 ))
python3 - "$base/settings.json" "$cap" <<'EOF'
import json, sys
p, cap = sys.argv[1], sys.argv[2]
s = json.load(open(p))
s["cache"]["ssd_cache_max_size"] = f"{cap}MB"
json.dump(s, open(p, "w"), indent=2)
EOF
echo "##### the cache is capped at $cap MB (${CAP_PCT:-60}% of the folder) from here"
start 3; echo "  after the start: $(disk)"; phase 3 ${P3:-15}
[ -z "${KEEP_CACHE:-}" ] && rm -rf "$base/cache"
echo "##### end $(date +%T); host load $(uptime | sed 's/.*averages: //')"
