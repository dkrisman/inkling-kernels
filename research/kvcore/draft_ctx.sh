#!/bin/bash
# kvcore: draft_ctx.py on side servers (:8011), one prompt cache per arm: the drafter's context after a restart.
#   stay:    conversation by conversation: turn 1, turn 2, turn 2 again              (one server)
#   full:    turn 2 with nothing cached but the system prompt (the whole prompt prefilled: the drafter's full context)
#   restart: turn 1, restart, turn 2, restart, turn 2 again                          (same prompts)
# STOCK=1: oMLX without this repo's kernels and switches. ARMS="stay full restart" (default) picks the arms.
#   OUT=dir tools/gpulock.py run --who lead --note "drafter context" --eta 25 -- research/small/memguard.sh -- research/kvcore/draft_ctx.sh
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
M=${MODEL:-${SIDE_MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}}
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
start() {   # start ARM N
  stop; LOG=$OUT/$1-side-$2.log
  (if [ "${STOCK:-}" = 1 ]; then LIVE_KERNELS=""; else source tools/live_env.sh; fi
   OMLX_BASE="$OUT/$1-base" nohup tools/side.sh "$LIVE_KERNELS" > "$LOG" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
}
step() { python3 research/kvcore/draft_ctx.py "$M" "$1" "$2" "$OUT/rows.jsonl" "$OUT/r1.json" "$LOG" 2>&1 | grep -v -i key; }
for arm in ${ARMS:-stay full restart}; do
  mkdir -m 700 "$OUT/$arm-base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$OUT/$arm-base/" || exit 1
  start $arm 1
  case $arm in
    stay) step pair stay;;
    full) step turn2 "nothing cached";;
    restart) step turn1 restart; start $arm 2; step turn2 "after a restart"; start $arm 3; step turn2 "restart, again";;
  esac
  stop; rm -rf "$OUT/$arm-base/cache"
done
python3 research/kvcore/draft_ctx.py --report "$OUT/rows.jsonl"; echo "load $(uptime | sed 's/.*averages: //')"
