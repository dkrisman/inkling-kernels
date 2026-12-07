#!/bin/bash
R=~/src/inkling-research/port-084; cd $R && source ~/src/inkling-kernels/tools/live_env.sh
P4=~/src/inkling-research/omlx-084-env/bin/python
B3=~/src/inkling-research/omlx-base-e45a; B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx
echo "depthgate: $($P4 -I test_depthgate.py 1024 30 2>&1 | grep -E 'narrowed|PASS|FAIL|Error' | tr '\n' ' ' | cut -c1-260)"
echo "attnfuse: $($P4 -I test_attnfuse.py 2>&1 | grep -E 'PASS|FAIL|Error' | tr '\n' ' ')"
OUT=~/src/inkling-research/ab-port084c-chat ROTATE=1 RUNS=2 $R/tools/ab_host.sh 4 "prod:OMLX_BASE=$B3" "port:OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4"
