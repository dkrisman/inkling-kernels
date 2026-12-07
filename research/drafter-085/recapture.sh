#!/bin/bash
# E109: re-capture the held-out distillation sequences on oMLX 0.8.5 with production's kernels (stored tokens, fresh
# taps and teacher log-probabilities; research/distill/recapture.py --split heldout). Sources: gen (385 held-out, captured
# on 0.8.3), gen-long-084 (54) and gen-code-084 (90), both captured on 0.8.4. Two workers per set, sets in turn.
#   tools/gpulock.py run --who lead -- research/small/memguard.sh -- research/drafter-085/recapture.sh [OUT:SRC ...]
# Result: the first 24 long sequences came back bit-identical to their 0.8.4 captures (taps and teacher), so the run
# was stopped there and only gen (0.8.3 captures) was replayed in full: recapture.sh gen:gen
cd "$(dirname "$0")/../.."; D=$HOME/src/inkling-research/distill
source tools/live_env.sh >/dev/null
for set in ${@:-gen-long:gen-long-084 gen-code:gen-code-084 gen:gen}; do
  out=$D/${set%%:*}-085h; src=$D/${set#*:}
  echo "##### $src -> $out $(date +%T)"
  for w in 0 1; do
    $OMLX_PY -I research/distill/recapture.py "$out" "$src" --split heldout --worker $w --workers 2 > "$out-w$w.log" 2>&1 &
  done
  wait
  echo "$(ls "$out" | grep -c 'npz$') files; AGX $(ioclasscount AGXResource | awk '{print $NF}'); errors $(grep -a -c -E 'Traceback|GuardTrip' "$out"-w?.log | paste -sd' ' -)"
done
echo "##### end $(date +%T)"
