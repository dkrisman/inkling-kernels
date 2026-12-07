#!/bin/bash
# Final pre-deploy checks of the 0.8.4 port (one GPU turn).
R=~/src/inkling-research/port-084; S=$R/port; cd $R && source ~/src/inkling-kernels/tools/live_env.sh
P3=~/.local/share/uv/tools/omlx/bin/python; P4=~/src/inkling-research/omlx-084-env/bin/python
B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx; M=mlx-community--Inkling-2-Mini-oQ4e-mtp
echo "##### A. multilingual teacher-forced logits, kernels vs stock of the same oMLX (256 steps)"
for lang in zh ja ko es de ru ar hi en; do
  pr=$(python3 -c "import json,sys; print(json.load(open('research/fidelity/langs.json'))[sys.argv[1]]['prompt'])" $lang)
  tx=$(python3 -c "import json,sys; print(json.load(open('research/fidelity/langs.json'))[sys.argv[1]]['text'])" $lang)
  a=$(cd ~/src/inkling-kernels && $P3 -I check_logits.py --kernels $LIVE_KERNELS --prompt "$pr" --seq-text "$tx" 2>&1 | grep 'patched' | sed 's/patched  vs stock: //' | cut -c1-48)
  b=$($P4 -I check_logits.py --kernels $LIVE_KERNELS --prompt "$pr" --seq-text "$tx" 2>&1 | grep 'patched' | sed 's/patched  vs stock: //' | cut -c1-48)
  echo "$lang | 0.8.3 prod: $a | 0.8.4 port: $b"
done
echo "##### B. port side server: join, greedy isolation, concurrency, short request"
env OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4 nohup $R/tools/side.sh "$LIVE_KERNELS" > $S/side-final.log 2>&1 &
for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null | grep -q 200 && break; sleep 2; done
python3 $R/tools/join_bench.py p84 --rounds 2
python3 $R/tools/concurrent_output_check.py p84 --stagger 0.7 --trials 3 | tail -4
python3 $R/tools/concurrency_bench.py p84final --levels 1,2,4 --rounds 2
python3 $R/tools/short_request_bench.py p84 --long 2 --rounds 2
echo "##### C. full benchmark"
cd bench
for spec in "t4|--runs 4" "edit|--runs 4 --prompts edit --max-tokens 4096" "codesuite|--runs 2 --prompts codesuite" "greedy|--runs 2 --temperature 0"; do
  lab=${spec%%|*}; args=${spec#*|}
  OMLX_URL=http://127.0.0.1:8011 python3 chat_bench.py $M p84f-$lab $args 2>&1 | grep -v -i key | grep "p84f-$lab" | awk '{print $1,$2,$3,$8}'
done
pid=$(lsof -t -iTCP:8011 -sTCP:LISTEN); [ -n "$pid" ] && kill $pid; while lsof -t -iTCP:8011 -sTCP:LISTEN >/dev/null; do sleep 1; done
echo "server errors: $(grep -a -c -E 'Traceback|Error' $S/side-final.log); AGXResource $(ioclasscount AGXResource)"
