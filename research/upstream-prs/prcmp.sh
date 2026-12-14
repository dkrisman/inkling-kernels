#!/bin/bash
# Open oMLX pull requests against this repository's version of the same feature, on the public model. Each pull
# request is applied on the oMLX release this repository runs on, so every arm shares one base.
# One fresh server (:8011) and one data folder per arm; the model alone, from the Hugging Face cache.
# An arm is NAME:TREE:MODE[:SET[:ENV[:GSET]]]
#   TREE  -     oMLX as installed (OMLX_BIN)
#         REF   the test tree (PRTREE: a git worktree of oMLX with the release's compiled kernels copied in),
#               checked out at REF before the server starts (prtest/N = pull request N's diff applied on the
#               release tag; the tag itself = a control that must read as the installed release does)
#   MODE  stock nothing of this repository is loaded and no INKLING_* or MLX_* variable is set
#         ours  this repository's kernels and switches as the author runs them (tools/live_env.sh, tools/side.sh);
#               with a TREE the hook runs on top of that tree
#   SET   key=json;key=json   model settings written for the model in the arm's data folder (a pull request's switch)
#   ENV   VAR=VAL;VAR=VAL     environment for the server (a ':' inside a value is written '@': the arm's fields are split at ':')
#   GSET  a.b=json;a.c=json   server settings written into the arm's settings.json (a pull request's switch)
# Steps per arm, each optional:
#   CHAT=N        chat bench, N runs of code / prose / explain / longctx (single requests, temperature of the bench)
#   CONC=4,8,16   concurrent short requests, ROUNDS rounds (default 2)
#   STEPS='cmd ;; cmd'   further commands run from the repository root with $U (the model) and $OUT set
#   OUT=dir ARMS="stock:-:stock pr5814:prtest/5814:stock ours:-:ours" CHAT=2 CONC=8,16 \
#     tools/gpulock.py run --who lead --note "..." --eta N -- research/small/memguard.sh -- research/upstream-prs/prcmp.sh
cd "$(dirname "$0")/../.."; REPO=$PWD; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT"
U=${MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}; export U OUT
BIN=${OMLX_BIN:-$HOME/.local/share/omlx-0.8.6rc1/bin/omlx}; PY=$(dirname "$BIN")/python; PRTREE=${PRTREE:-$HOME/src/omlx-prtest/tree}
export INKLING_BENCH=${INKLING_BENCH:-bench}
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
echo "##### $("$BIN" --version 2>/dev/null | head -1) ($BIN); model $U; $(date '+%d %b %T'); load $(uptime | sed 's/.*averages: //'); ffmpeg $(pgrep -x ffmpeg | wc -l | tr -d ' ')"
for arm in ${ARMS:?ARMS}; do
  IFS=: read name tree mode sets envs gsets <<< "$arm"
  base=$OUT/base-$name; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/" || exit 1
  empty=$(python3 tools/side_only.py "$base" "$U") || exit 1
  python3 - "$base" "$U" "$sets" "$gsets" <<'EOF' || exit 1
import json, sys
base, model, sets, gsets = sys.argv[1:5]
p = base + "/settings.json"
g = json.load(open(p))
for kv in filter(None, gsets.split(";")):
    k, v = kv.split("=", 1)
    node = g
    for part in k.split(".")[:-1]:
        node = node[part]
    assert k.split(".")[-1] in node, f"settings.json has no {k}"
    node[k.split(".")[-1]] = json.loads(v)
json.dump(g, open(p, "w"), indent=2)
p = base + "/model_settings.json"
s = json.load(open(p))
for kv in filter(None, sets.split(";")):
    k, v = kv.split("=", 1)
    s["models"][model][k] = json.loads(v)
json.dump(s, open(p, "w"), indent=2)
m = s["models"][model]
print("  model settings: " + ", ".join(f"{k} {m[k]}" for k in sorted(m) if k.startswith(("mtp_", "turboquant_kv", "dflash", "specprefill")) or k in sets))
EOF
  stop
  if [ "$tree" != - ]; then
    git -C "$PRTREE" checkout -q --detach "$tree" || exit 1
    # the tree's bytecode goes to the arm's own folder, so no arm reads another checkout's and nothing is removed
    export PYTHONPYCACHEPREFIX=$OUT/pyc-$name
    echo "  tree: $tree = $(git -C "$PRTREE" log --oneline -1 | cut -c1-90); imports $(cd "$OUT" && PYTHONPATH=$PRTREE "$PY" -c 'import omlx; print(omlx.__file__, omlx.__version__)')"
  else
    unset PYTHONPYCACHEPREFIX
  fi
  if [ "$mode" = ours ]; then
    (export OMLX_BIN=$BIN; source tools/live_env.sh; export INKLING_DSPARK_LONG_WEIGHTS=
     for kv in ${envs//;/ }; do export "${kv//@/:}"; done
     [ "$tree" != - ] && export SIDE_PYPATH=$PRTREE
     OMLX_MODEL_DIR=$empty OMLX_BASE="$base" nohup tools/side.sh "$LIVE_KERNELS" > "$OUT/side-$name.log" 2>&1 &)
  else
    (for v in $(env | grep -o -E '^(INKLING|MLX)_[A-Za-z0-9_]*'); do unset "$v"; done; unset PYTHONPATH
     [ "$tree" != - ] && export PYTHONPATH=$PRTREE
     for kv in ${envs//;/ }; do export "${kv//@/:}"; done
     nohup "$BIN" serve --host 127.0.0.1 --port 8011 --model-dir "$empty" --memory-guard-gb 470 --base-path "$base" > "$OUT/side-$name.log" 2>&1 &)
  fi
  up=0; for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && { up=1; break; }; sleep 2; done
  echo "##### $name (tree $tree, $mode${sets:+, $sets}${envs:+, $envs}${gsets:+, $gsets}) $(date +%T); load $(uptime | sed 's/.*averages: //'); ffmpeg $(pgrep -x ffmpeg | wc -l | tr -d ' ')"
  if [ $up = 0 ]; then echo "  the server did not come up:"; grep -a -E "Error|Traceback" -A4 "$OUT/side-$name.log" | tail -12 | cut -c1-220 | sed 's/^/    /'; stop; continue; fi
  [ -n "${CHAT:-}" ] && (cd "$INKLING_BENCH" && OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py "$U" "pr-$name" --runs $CHAT --prompts ${CHAT_PROMPTS:-code,prose,explain,longctx} 2>&1 \
    | grep -v -i key | grep -E "pr-$name ") | tee "$OUT/chat-$name.txt" | awk '{s[$2]+=$8; n[$2]++; a[$2]=a[$2] " " $8} END {for (k in s) printf "  chat %s: %.1f tok/s (%s )\n", k, s[k]/n[k], a[k]}' | sort
  [ -n "${CONC:-}" ] && python3 tools/concurrency_bench.py "pr-$name" --model "$U" --levels $CONC --rounds ${ROUNDS:-2} --url http://127.0.0.1:8011 --out "$OUT/conc.jsonl" 2>&1 \
    | grep -v -i key | grep -E "n=|Error|Traceback" | sed -E 's/^pr-[^ ]+ //; s/, distinct-4.*//' | sed 's/^/  concurrent /'
  if [ -n "${STEPS:-}" ]; then
    while IFS= read -r cmd; do
      [ -n "${cmd// /}" ] && (eval "$cmd") 2>&1 | grep -v -i key | sed 's/^/  /'
    done <<< "${STEPS//;;/$'\n'}"
  fi
  echo "  host at the arm's end: load $(uptime | sed 's/.*averages: //'); ffmpeg $(pgrep -x ffmpeg | wc -l | tr -d ' ')"
  stop
  python3 - "$OUT/side-$name.log" <<'EOF'
import re, sys
log = open(sys.argv[1], errors="ignore").read()
rows = re.findall(r"MTP\[\d+\] finish=\S+ tokens=(\d+) cycles=(\d+) tok/cycle=([\d.]+) accept=\d+/\d+ \(([\d.]+)%\).*?timing\[backbone=([\d.]+)ms mtp=([\d.]+)ms", log)
rows = [r for r in rows if int(r[0]) >= 100]
if rows:
    n = len(rows)
    print(f"  server log: {n} requests of 100+ tokens; tokens per cycle {sum(float(r[2]) for r in rows) / n:.3f}, accepted {sum(float(r[3]) for r in rows) / n:.1f}%, "
          f"backbone {sum(float(r[4]) / int(r[1]) for r in rows) / n:.2f} ms per cycle, drafting {sum(float(r[5]) / int(r[1]) for r in rows) / n:.2f}")
for line in re.findall(r"Prefix cache restore[^\n]*", log)[:6]:
    print("  " + line[:200])
EOF
  echo "  server log: errors $(grep -a -c -E 'Traceback| ERROR ' "$OUT/side-$name.log"); hook: $(grep -a -h -c 'inkling-kernels' "$OUT/side-$name.log") lines"
  grep -a -E " ERROR |Traceback" -A3 "$OUT/side-$name.log" | sed -E 's/^[0-9-]+ [0-9:,]+ - //' | cut -c1-220 | sort | uniq -c | sort -rn | head -4 | sed 's/^/    /'
  echo "  disk: prompt cache $(find "$base/cache" -type f -print0 2>/dev/null | xargs -0 stat -f %z 2>/dev/null | awk '{s+=$1; n++} END {printf "%.2f GB in %d files", s/2^30, n}')"
  [ -n "${KEEP_CACHE:-}" ] || rm -rf "$base/cache"
done
[ -d "$PRTREE" ] && git -C "$PRTREE" checkout -q --detach "${PRTREE_REST:-v0.8.6rc1}"
echo "##### end $(date +%T); load $(uptime | sed 's/.*averages: //')"
