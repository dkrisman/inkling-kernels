#!/bin/bash
# How busy the GPU is while serving (E137): a side server (:8011) at production's settings, macmon every 200 ms
# (GPU active share, clock, power; no sudo), ioreg's "Device Utilization %" every second, the server's CPU time per window.
#   OUT=newdir tools/gpulock.py run --who lead --eta 12 -- research/small/memguard.sh -- research/gpuuse/gpu_use.sh
#     LEVELS=1,4,8,16,32 ROUNDS=3 (round 0 is a warm-up): that many short requests at once, 1,024 new tokens each
#   OUT=newdir DRIVE=drive_long.py LEVELS=100000,40000 ... gpu_use.sh: one cold prompt of about that many tokens each
#   python3 research/gpuuse/table.py OUT: the table per window
OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; LEVELS=${LEVELS:-1,4,8,16,32}; ROUNDS=${ROUNDS:-3}
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE/../.." || exit 1
export INKLING_BENCH=bench
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
export SIDE_MODEL=${MODEL:-${SIDE_MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}}
if [ -n "${MODEL:-}" ]; then   # MODEL=name: that model alone, from the Hugging Face cache (tools/side_only.py)
  export OMLX_BASE=$OUT/base; mkdir -p -m 700 "$OMLX_BASE" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$OMLX_BASE/" || exit 1
  OMLX_MODEL_DIR=$(python3 tools/side_only.py "$OMLX_BASE" "$MODEL") && export OMLX_MODEL_DIR || exit 1
fi
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
stop
(source tools/live_env.sh; export INKLING_DSPARK_LONG_WEIGHTS=; nohup tools/side.sh "$LIVE_KERNELS" > "$OUT/side.log" 2>&1 &)
for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN | head -1); [ -n "$pid" ] || { echo "side server did not start"; exit 1; }
echo "##### side server pid $pid $(date +%T); host load $(uptime | sed 's/.*averages: //'); ffmpeg $(pgrep -c ffmpeg 2>/dev/null || pgrep ffmpeg | wc -l | tr -d ' ')"
macmon pipe -i 200 > "$OUT/macmon.jsonl" & mm=$!
(while :; do echo "$(date +%s) $(ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | tr '\n' ' ')"; sleep 1; done) > "$OUT/ioreg.txt" & io=$!
python3 "$HERE/${DRIVE:-drive.py}" "$OUT" "$pid" "$LEVELS" "$ROUNDS" 2>&1 | grep -v -i key
kill $mm $io 2>/dev/null
echo "  errors $(grep -a -c -E 'Traceback| ERROR ' "$OUT/side.log"); host load $(uptime | sed 's/.*averages: //')"
stop
echo "##### end $(date +%T)"
