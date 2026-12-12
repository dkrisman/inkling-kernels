#!/bin/bash
# kvcore M4: the packed KV cache on a side server (:8011), one fresh server per arm.
# An arm is NAME[:KERNELS][:VAR,VAR,...][:VAR=VAL,...] ("live" = production's
# kernel list and switches, which include kvpack fit4 since E118; "pack" = the same, kept for older command lines;
# "plain" = production's without kvpack, the setup before). Steps per arm, each optional:
#   CHAT=N          chat bench, N runs per prompt (short prompts: must not change)
#   CONC=4,8        concurrent short requests
#   SIZES=a,b       long_ctx.py: single long prompts, cold and again (the live cache is reused); RECHECK=1: each once
#                   more after the others (restored from the SSD prompt cache)
#   TRACE=a,b       trace_long.py: footprint per phase (prefill, decode, after the reply) and decode speed per stretch
#   TURNS=a,b,c     turns.py: a conversation growing by a, b, c tokens of text per turn, each turn restoring the last
#   DISK=1          the prompt cache's size on disk after the arm (KV blocks; sliding-window snapshots apart)
#   CHAIN=1         each arm starts with the prompt cache the arm before it left (do servers read each other's blocks?)
#   ACCEPT="--contexts 8 --questions 8"   accept_long.py: draft acceptance on long contexts (set INKLING_CONC_BATCH=99,
#                   INKLING_GATE_FORCE=3 in the arm); compare arms with accept_cmp.py
#   MIXLONG="1:60000:16 0:0:16"   mixed_long.py: M short requests while L long ones decode (and alone, L = 0)
#   SHORTLONG=1     short_after_long.py: short requests that share a prefix a long request stored (INKLING_KV_SHORT)
#   NEEDLE="--tokens 100000 --rounds 2"   recall of planted codes
#   LONGCONC=6:60000   N long requests at once (TOKENS each)
#   MIXED=3:110000:8   N long requests at once, 8 short ones started 20 s later
#   OUT=dir tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/kvcore/m4_server.sh "live pack:pack::INKLING_KV_FORMAT=fit4"
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"; ARMS=${1:?arms}
[ -f tools/lab_env.sh ] && . tools/lab_env.sh    # the author's machine only (not in the public repository)
export INKLING_BENCH=${INKLING_BENCH:-bench}; U=${MODEL:-${SIDE_MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}}; export SIDE_MODEL=$U
# MODEL=name: that model alone, from the Hugging Face cache (tools/side_only.py on each arm's data folder).
only_model() { OMLX_MODEL_DIR=$(python3 tools/side_only.py "$1" "$MODEL") && export OMLX_MODEL_DIR; }
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
for arm in $ARMS; do
  IFS=: read name kern unset_vars set_vars <<< "$arm"
  base=$OUT/base-$name; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/" || exit 1
  if [ -n "${MODEL:-}" ]; then only_model "$base" || exit 1; fi
  [ -n "${CHAIN:-}" ] && [ -n "${prev:-}" ] && [ -d "$prev/cache" ] && mv "$prev/cache" "$base/cache"
  stop
  (source tools/live_env.sh; export INKLING_DSPARK_LONG_WEIGHTS=
   for v in ${unset_vars//,/ }; do unset $v; done
   for kv in ${set_vars//,/ }; do export "$kv"; done
   case "${kern:-live}" in live|pack) K=$LIVE_KERNELS;; plain) K=${LIVE_KERNELS%,kvpack}; unset INKLING_KV_FORMAT;; -) K="";; *) K=$kern;; esac
   OMLX_BASE="$base" nohup tools/side.sh "$K" > "$OUT/side-$name.log" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  echo "##### $name (kernels ${kern:-live}; set ${set_vars:-nothing}) $(date +%T); host load $(uptime | sed 's/.*averages: //')"
  [ -n "${CHAT:-}" ] && (cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py "$U" "m4-$name" --runs $CHAT --prompts code,prose,explain,longctx 2>&1 \
    | grep -v -i key | grep -E "m4-$name ") | tee "$OUT/chat-$name.txt" | awk '{s[$2]+=$8; n[$2]++} END {printf "  decode tok/s:"; for (k in s) printf " %s %.1f", k, s[k]/n[k]; printf " (%d runs each)\n", n["code"]}'
  [ -n "${CONC:-}" ] && python3 tools/concurrency_bench.py "m4-$name" --model "$U" --levels $CONC --rounds 1 --url http://127.0.0.1:8011 --out "$OUT/conc.jsonl" 2>&1 \
    | grep -v -i key | grep -E "n=|Error|Traceback" | sed -E 's/^m4-[^ ]+ //; s/ round 0: wall [0-9.]+ s,//; s/, distinct-4.*//' | sed 's/^/  concurrent /'
  [ -n "${SIZES:-}" ] && python3 research/kvcore/long_ctx.py $U --sizes $SIZES --conc 0 ${RECHECK:+--recheck} 2>&1 | grep -v -i key | grep -E "^cold|^again|^later|^per prompt|HTTP|Error" | sed 's/^/  /'
  [ -n "${TRACE:-}" ] && python3 research/kvcore/trace_long.py $U --sizes $TRACE 2>&1 | grep -v -i key | sed 's/^/  /'
  tv=TURNS_$name; turns=${!tv:-${TURNS:-}}   # TURNS_<arm>=... gives one arm its own turns (a chained arm that goes further)
  [ -n "$turns" ] && python3 research/kvcore/turns.py $U --turns $turns ${TURNS_ARGS:-} 2>&1 | grep -v -i key | sed 's/^/  /'
  [ -n "${ACCEPT:-}" ] && python3 research/kvcore/accept_long.py $name --log "$OUT/side-$name.log" --out "$OUT/accept.jsonl" $ACCEPT 2>&1 | grep -v -i key | sed 's/^/  /'
  for m in ${MIXLONG:-}; do     # MIXLONG="1:60000:16 0:0:16": L long requests of TOKENS tokens decoding, M short ones started with them
    IFS=: read ml mt ms ns nl <<< "$m"    # optional: new tokens of each short request, of each long request (L:TOKENS:M:NS:NL)
    python3 research/kvcore/mixed_long.py $U --long $ml --tokens $mt --short $ms ${ns:+--new-short $ns} ${nl:+--new-long $nl} 2>&1 | grep -v -i key | sed 's/^/  /'
  done
  [ -n "${SHORTLONG:-}" ] && python3 research/kvcore/short_after_long.py $U 2>&1 | grep -v -i key | sed 's/^/  /'
  [ -n "${NEEDLE:-}" ] && python3 research/kvcore/needle.py $U $NEEDLE 2>&1 | grep -v -i key | sed 's/^/  /'
  if [ -n "${LONGCONC:-}" ]; then
    python3 research/kvcore/long_ctx.py $U --sizes 2000 --conc ${LONGCONC%%:*} --conc-tokens ${LONGCONC##*:} 2>&1 | grep -v -i key | grep -E "at once|answered|HTTP|Error|footprint" | sed 's/^/  /'
  fi
  if [ -n "${MIXED:-}" ]; then            # MIXED=N:TOKENS:M: N long requests at once, M short ones started 20 s later
    IFS=: read mn mt mm <<< "$MIXED"
    echo "  mixed: $mn requests of ~$mt tokens at once, with $mm short ones started 20 s later"
    python3 research/kvcore/long_ctx.py $U --sizes 2000 --conc $mn --conc-tokens $mt 2>&1 | grep -v -i key | grep -E "at once|HTTP|Error" | sed 's/^/    /' &
    sleep 20
    python3 tools/concurrency_bench.py "m4-$name-mixed" --model "$U" --levels $mm --rounds 1 --url http://127.0.0.1:8011 --out "$OUT/conc.jsonl" 2>&1 \
      | grep -v -i key | grep -E "n=|Error|Traceback" | sed -E 's/^m4-[^ ]+ //; s/ round 0: wall [0-9.]+ s,//; s/, distinct-4.*//' | sed 's/^/    short /'
    wait
  fi
  stop
  if [ -n "${DISK:-}" ]; then
    echo "  disk: KV blocks $(find "$base/cache" -name '*.safetensors' -not -path '*boundary*' -not -path '*gdn*' 2>/dev/null | wc -l | tr -d ' ') files, $(find "$base/cache" -name '*.safetensors' -not -path '*boundary*' -not -path '*gdn*' -print0 2>/dev/null | xargs -0 stat -f %z 2>/dev/null | awk '{s+=$1} END {printf "%.2f GB", s/2^30}'); whole cache folder $(du -sk "$base/cache" 2>/dev/null | awk '{printf "%.2f GB", $1/2^20}')"
    echo "  sliding-window snapshots: $(find "$base/cache/_gdn_sidecars" -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ') files, $(find "$base/cache/_gdn_sidecars" -name '*.safetensors' -print0 2>/dev/null | xargs -0 stat -f %z 2>/dev/null | awk '{s+=$1} END {printf "%.2f GB", s/1e9}'); $(grep -a -o 'snapthin: [0-9]* stores so far.*' "$OUT/side-$name.log" | tail -1 | cut -c1-200)"
    echo "  restores: $(grep -a -o 'Prefix cache restore[^:]*: source=[a-z]* cached=[0-9]* suffix=[0-9]*' "$OUT/side-$name.log" | sed -E 's/Prefix cache restore[^:]*: source=//' | tr '\n' ';' | cut -c1-300)"
    grep -a -E "kvpack trace: whole-history" "$OUT/side-$name.log" | sed -E 's/^.*kvpack trace: /  /' | cut -c1-260 | head -6
  fi
  if [ -n "${CHAIN:-}" ]; then
    echo "  scan: $(grep -a -o 'SSD cache scan complete.*' "$OUT/side-$name.log" | head -1 | cut -c1-200)"; prev=$base
  else
    rm -rf "$base/cache"
  fi
  echo "  errors $(grep -a -c -E 'Traceback| ERROR ' "$OUT/side-$name.log"); kvpack: $(grep -a -c 'kvpack: packing a request' "$OUT/side-$name.log") requests packed ($(grep -a -o 'packing a request.s full-attention caches at [0-9]* rows' "$OUT/side-$name.log" | grep -o '[0-9]* rows' | paste -sd' ' -))"
  grep -a -E " ERROR |Traceback" -A3 "$OUT/side-$name.log" | sed -E 's/^[0-9-]+ [0-9:,]+ - //' | cut -c1-220 | sort | uniq -c | sort -rn | head -6 | sed 's/^/    /'
done
[ -n "${CHAIN:-}" ] && [ -n "${prev:-}" ] && rm -rf "$prev/cache"
echo "##### end $(date +%T)"
