#!/bin/bash
# Run a command and kill it if memory starts going to the compressor or free memory runs out (E76).
#   research/small/memguard.sh -- cmd args...
# MEMGUARD_LOG=file: a line every 2 s. Kill when production (:8000) loses more than PROD_DROP_GB (default 1) of resident
# memory, free memory falls below FREE_MIN_PCT (default 5) or the compressor grows by COMP_MAX_GB (default 48; a 330 GB
# load puts its own pages there for a while).
# A standalone 330 GB model that is not wired pushed production's buffers into the compressor (E76).
COMP_MAX_GB=${COMP_MAX_GB:-48}; FREE_MIN_PCT=${FREE_MIN_PCT:-5}; PROD_DROP_GB=${PROD_DROP_GB:-1}
prss() { local p; p=$(lsof -t -iTCP:8000 -sTCP:LISTEN | head -1); [ -n "$p" ] && echo $(( $(ps -o rss= -p $p 2>/dev/null || echo 0) / 1024 )) || echo 0; }
[ "$1" = "--" ] && shift
comp() { vm_stat | awk '/stored in compressor/ {gsub(/\./,"",$NF); print $NF}'; }
c0=$(comp); r0=$(prss)
"$@" &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 2
  free=$(memory_pressure 2>/dev/null | tail -1 | grep -o '[0-9]*%' | tr -d %)
  grow=$(( ($(comp) - c0) * 16384 / 1073741824 ))
  r=$(prss)
  [ -n "${MEMGUARD_LOG:-}" ] && echo "$(date +%H:%M:%S) compressor +${grow} GB, free ${free}%, production RSS ${r} MB (start ${r0})" >> "$MEMGUARD_LOG"
  if [ "$grow" -ge "$COMP_MAX_GB" ] || { [ -n "$free" ] && [ "$free" -lt "$FREE_MIN_PCT" ]; } || [ $(( r0 - r )) -gt $(( PROD_DROP_GB * 1024 )) ]; then
    echo "memguard: killing $pid (compressor +${grow} GB, free ${free}%, production RSS ${r} MB, start ${r0})" >&2
    pkill -TERM -P $pid 2>/dev/null; kill -TERM $pid 2>/dev/null; sleep 5; pkill -KILL -P $pid 2>/dev/null; kill -KILL $pid 2>/dev/null
    exit 99
  fi
done
wait $pid
