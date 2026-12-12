#!/bin/bash
# kvcore M4: m4_server.sh arms one at a time, each only on a quiet machine (no ffmpeg, 1-minute load under 3.5), and
# run again (at most 3 times) if another job started while it ran. Benchmarks on a busy machine do not count.
#   OUT=dir [CHAT=.. CONC=.. SIZES=..] research/kvcore/m4_quiet.sh "live pack:pack::INKLING_KV_FORMAT=fit4 ..."
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"
load1() { sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'; }
quiet() { ! pgrep -x ffmpeg >/dev/null && awk -v l="$(load1)" 'BEGIN {exit !(l < 3.5)}'; }
for arm in $1; do
  name=${arm%%:*}
  for try in 1 2 3; do
    n=0; ok=0
    while [ $n -lt 480 ]; do if quiet; then ok=$((ok + 1)); [ $ok -ge 3 ] && break; else ok=0; fi; sleep 20; n=$((n + 1)); done
    [ $ok -ge 3 ] || { echo "##### $name: the machine never got quiet (load $(load1)); not run"; continue 2; }
    rm -rf "$OUT/base-$name" "$OUT/side-$name.log"
    tools/gpulock.py run --who lead --note "kvcore M4 side-server numbers, $name" --eta 15 -- research/small/memguard.sh -- research/kvcore/m4_server.sh "$arm" > "$OUT/arm-$name-$try.txt" 2>&1
    if pgrep -x ffmpeg >/dev/null || awk -v l="$(load1)" 'BEGIN {exit !(l > 6)}'; then
      echo "##### $name try $try: another job ran (load $(load1)): discarded"; grep -v gpulock "$OUT/arm-$name-$try.txt" | sed 's/^/  (busy) /' | cut -c1-200
    else
      grep -v -E "gpulock|^##### end" "$OUT/arm-$name-$try.txt"; echo "  (quiet: load at the end $(load1))"; break
    fi
  done
done
echo "##### end $(date +%T)"
