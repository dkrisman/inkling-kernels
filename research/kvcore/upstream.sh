#!/bin/bash
# kvcore M7: the numbers for the upstream note, on oMLX as released with the public model: nothing of this repo is
# loaded except, in the packed arm, kvpack alone. One fresh server (:8011) and one prompt cache per arm.
#   stock     oMLX as installed: no hook on the path, no INKLING_* or MLX_* variable
#   affine8   the same with turboquant_kv_scheme affine8 for the model (oMLX's own 8-bit KV path)
#   packed    the hook with INKLING_KERNELS=kvpack INKLING_KV_FORMAT=fit4 (4-bit records) and nothing else
#   chunkN    stock with oMLX's flash-decode keys per partial for full layers set to N (1,024 as released;
#             research/kvcore/stock-chunk-hook, nothing else loaded)
# TRACE=none CHAT=3 CONC=4,8,16: short prompts and concurrent short requests instead (must not change).
# Per arm: trace_long.py (each size cold, then again from the prompt cache: first token, decode speed, footprint per
# phase), then from the server's log the backbone time per MTP cycle of each request, and the cache folder's size.
# The data folder is a copy of ~/.omlx's two settings files with MODEL as the only default and nothing pinned; the
# model folder is empty, so the server sees the Hugging Face cache only and loads MODEL alone.
#   OMLX_BIN=~/.local/share/omlx-0.8.5/bin/omlx OUT=dir TRACE=66000,211000,850000 ARMS="stock affine8 packed" \
#     tools/gpulock.py run --who lead --note "upstream numbers" --eta 90 -- research/small/memguard.sh -- research/kvcore/upstream.sh
cd "$(dirname "$0")/../.."; OUT=${OUT:?OUT=dir}; mkdir -p "$OUT/no-models"
M=${MODEL:-mlx-community--Inkling-2-Mini-oQ4e-mtp}; BIN=${OMLX_BIN:-$HOME/.local/share/omlx-0.8.5/bin/omlx}; REPO=$PWD
stop() { local p; p=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$p" ] && kill $p; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done; sleep 3; }
echo "##### $("$BIN" --version 2>/dev/null | head -1) ($BIN); model $M; $(sw_vers -productVersion); $(date '+%d %b %T')"
for arm in ${ARMS:-stock affine8 packed}; do
  base=$OUT/base-$arm; mkdir -m 700 "$base" && cp -p ~/.omlx/settings.json ~/.omlx/model_settings.json "$base/" || exit 1
  python3 - "$base" "$M" "$arm" "$OUT/no-models" <<'EOF' || exit 1
import json, sys
base, model, arm, empty = sys.argv[1:5]
p = base + "/model_settings.json"
s = json.load(open(p))
assert model in s["models"], f"{model} has no entry in model_settings.json"
for name, m in s["models"].items():
    m["is_default"], m["is_pinned"] = name == model, False
if arm == "affine8":
    s["models"][model].update(turboquant_kv_enabled=True, turboquant_kv_scheme="affine8", turboquant_kv_bits=8.0)
json.dump(s, open(p, "w"), indent=2)
p = base + "/settings.json"
s = json.load(open(p))
s["model"]["model_dirs"], s["model"]["model_dir"] = [empty], empty
json.dump(s, open(p, "w"), indent=2)
m = json.load(open(base + "/model_settings.json"))["models"][model]
print("  model settings: " + ", ".join(f"{k} {m[k]}" for k in sorted(m) if k.startswith(("mtp_", "turboquant_kv"))))
EOF
  stop
  (for v in $(env | grep -o -E '^(INKLING|MLX)_[A-Za-z0-9_]*'); do unset "$v"; done; unset PYTHONPATH
   [ "$arm" = packed ] && export PYTHONPATH="$REPO/omlx_hook" INKLING_KERNELS=kvpack INKLING_KV_FORMAT=fit4
   case "$arm" in chunk*) export PYTHONPATH="$REPO/research/kvcore/stock-chunk-hook" STOCK_DECODE_CHUNK=${arm#chunk};; esac
   nohup "$BIN" serve --host 127.0.0.1 --port 8011 --model-dir "$OUT/no-models" --memory-guard-gb 470 --base-path "$base" > "$OUT/side-$arm.log" 2>&1 &)
  for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
  echo "##### $arm $(date +%T); host load $(uptime | sed 's/.*averages: //'); ffmpeg $(pgrep -x ffmpeg | wc -l | tr -d ' ')"
  grep -a -h "inkling-kernels" "$OUT/side-$arm.log" | head -4 | cut -c1-200 | sed 's/^/  hook: /'
  [ "${TRACE:-}" != none ] && python3 research/kvcore/trace_long.py "$M" --sizes ${TRACE:-66000,211000,850000} 2>&1 | grep -v -i key | sed 's/^/  /'
  [ -n "${CHAT:-}" ] && (cd "${INKLING_BENCH:-bench}" && OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py "$M" "up-$arm" --runs $CHAT --prompts code,prose,explain,longctx 2>&1 \
    | grep -v -i key | grep -E "up-$arm ") | tee "$OUT/chat-$arm.txt" | awk '{s[$2]+=$8; n[$2]++} END {printf "  short prompts, decode tok/s:"; for (k in s) printf " %s %.1f", k, s[k]/n[k]; printf " (%d runs each)\n", n["code"]}'
  [ -n "${CONC:-}" ] && python3 tools/concurrency_bench.py "up-$arm" --model "$M" --levels $CONC --rounds ${ROUNDS:-2} --url http://127.0.0.1:8011 --out "$OUT/conc.jsonl" 2>&1 \
    | grep -v -i key | grep -E "n=|Error|Traceback" | sed -E 's/^up-[^ ]+ //; s/, distinct-4.*//' | sed 's/^/  concurrent /'
  echo "  host at the arm's end: load $(uptime | sed 's/.*averages: //'); ffmpeg $(pgrep -x ffmpeg | wc -l | tr -d ' ')"
  stop
  python3 - "$OUT/side-$arm.log" <<'EOF'
import re, sys
log = open(sys.argv[1], errors="ignore").read()
rows = re.findall(r"MTP\[\d+\] finish=\S+ tokens=(\d+) cycles=(\d+) tok/cycle=([\d.]+) accept=\d+/\d+ \(([\d.]+)%\).*?timing\[backbone=([\d.]+)ms mtp=([\d.]+)ms", log)
for tokens, cycles, tpc, acc, backbone, mtp in rows:
    if int(tokens) >= 100:
        print(f"  request: {tokens} tokens in {cycles} cycles ({tpc} per cycle, {acc}% accepted); backbone {float(backbone) / int(cycles):.1f} ms per cycle, "
              f"drafting {float(mtp) / int(cycles):.1f}")
for line in re.findall(r"Prefix cache restore[^\n]*", log)[:8]:
    print("  " + line[:200])
EOF
  echo "  disk: KV blocks $(find "$base/cache" -name '*.safetensors' -not -path '*boundary*' -not -path '*gdn*' -print0 2>/dev/null | xargs -0 stat -f %z 2>/dev/null | awk '{s+=$1} END {printf "%.2f GB", s/2^30}'); sliding-window snapshots $(find "$base/cache/_gdn_sidecars" -name '*.safetensors' -print0 2>/dev/null | xargs -0 stat -f %z 2>/dev/null | awk '{s+=$1} END {printf "%.2f GB", s/2^30}'); whole folder $(du -sk "$base/cache" 2>/dev/null | awk '{printf "%.2f GB", $1/2^20}')"
  echo "  server log: errors $(grep -a -c -E 'Traceback| ERROR ' "$OUT/side-$arm.log"); requests packed $(grep -a -c 'kvpack: packing a request' "$OUT/side-$arm.log")"
  grep -a -E " ERROR |Traceback" -A3 "$OUT/side-$arm.log" | sed -E 's/^[0-9-]+ [0-9:,]+ - //' | cut -c1-220 | sort | uniq -c | sort -rn | head -5 | sed 's/^/    /'
  rm -rf "$base/cache"
done
echo "##### end $(date +%T); host load $(uptime | sed 's/.*averages: //')"
