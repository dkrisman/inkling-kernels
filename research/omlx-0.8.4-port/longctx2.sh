#!/bin/bash
cd ~/src/inkling-research/port-084 && source ~/src/inkling-kernels/tools/live_env.sh
P4=~/src/inkling-research/omlx-084-env/bin/python
for ctx in 65536 131072; do
  echo "ctx $ctx ours-0.8.4 (vattn on long): $(timeout 900 $P4 -I decode_bench.py --rows 3 --ctx $ctx --steps 60 --kernels $LIVE_KERNELS 2>&1 | grep -E 'ms/block|rror' | tail -1)"
  [ $ctx = 131072 ] && echo "ctx $ctx stock-0.8.4: $(timeout 900 $P4 -I decode_bench.py --rows 3 --ctx $ctx --steps 60 2>&1 | grep -E 'ms/block|rror' | tail -1)"
  [ $ctx = 131072 ] && echo "ctx $ctx ours-0.8.3: $(cd ~/src/inkling-kernels && timeout 900 ~/.local/share/uv/tools/omlx/bin/python -I decode_bench.py --rows 3 --ctx $ctx --steps 60 --kernels $LIVE_KERNELS 2>&1 | grep -E 'ms/block|rror' | tail -1)"
done
echo "logits: $($P4 -I check_logits.py --kernels $LIVE_KERNELS --steps 128 2>&1 | grep patched | cut -c1-90)"
