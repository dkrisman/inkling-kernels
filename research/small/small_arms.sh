#!/bin/bash
# Inkling 2 Small on a side server (:8011), one arm after another (E76).
#   GPULOCK_WHO=small research/small/small_arms.sh OUTDIR "name|mtp|levels|ENV=V ..." ...
# mtp: asis (Small's model settings: MTP on, adaptive max depth 4) | fixedN (MTP fixed depth N) | off
# Every INKLING_* switch is unset first (stock 0.8.4); an arm's ENV list turns pieces back on.
# Each arm gets its own oMLX data folder (copies of ~/.omlx's settings, edited in place, never printed) with Mini
# unpinned, so the side server doesn't preload Mini next to Small's 318 GiB. ROUNDS (default 2).
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "small arms $*" --eta "${GPULOCK_ETA:-60}" -- "$0" "$@"; fi
S=$HOME/src/inkling-kernels/tools; OUT=$1; shift; mkdir -p $OUT
source $S/live_env.sh
for v in $(env | grep -o '^INKLING_[A-Z0-9_]*'); do unset $v; done
SMALL=mlx-community--Inkling-2-Small-oQ4e
stop() { pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid && while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3
         echo "AGXResource after stop: $(ioclasscount AGXResource | tail -1)"; }
for spec in "$@"; do
  IFS='|' read -r name mtp levels envs <<< "$spec"
  stop
  base=$OUT/base-$name; mkdir -m 700 $base && cp -p $HOME/.omlx/settings.json $HOME/.omlx/model_settings.json $base/ || exit 1
  python3 - "$base/model_settings.json" "$SMALL" "$mtp" <<'EOF'
import json, sys
p, small, mtp = sys.argv[1:]
d = json.load(open(p))
m = d["models"]
for k, v in m.items():
    v["is_pinned"] = False
s = m[small]
s.pop("mtp_fixed_depth", None)
if mtp == "off":
    s["mtp_enabled"] = False
elif mtp.startswith("fixed"):
    s["mtp_enabled"] = True
    s["mtp_fixed_depth"] = int(mtp[5:])
json.dump(d, open(p, "w"), indent=2)
EOF
  echo "##### $name: mtp=$mtp levels=$levels env: $envs   ($(date +%H:%M:%S); free $(memory_pressure | tail -1))"
  env $envs OMLX_BASE=$base nohup $S/side.sh "" > $OUT/side-$name.log 2>&1 &
  for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  t0=$(date +%s)
  python3 $S/concurrency_bench.py $name --model $SMALL --out $OUT/bench.jsonl --levels $levels --rounds ${ROUNDS:-2} 2>&1 | grep -v -i key | grep "n=\|Error\|rror:"
  echo "  (bench incl. load + warm-up $(( $(date +%s) - t0 )) s; AGXResource $(ioclasscount AGXResource | tail -1))"
  grep -a "inkling-kernels:" $OUT/side-$name.log | sed 's/.*WARNING - //' | sort | uniq -c | head -8
  grep -a "MTP\[" $OUT/side-$name.log | tail -2 | cut -c1-240
  grep -ai "traceback" $OUT/side-$name.log | head -3
done
stop
