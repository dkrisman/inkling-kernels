#!/bin/bash
# Port (0.8.4) vs production (0.8.3), side server, separate data folders: chat 4 rounds, edit 3 rounds.
R=~/src/inkling-research/port-084; source ~/src/inkling-kernels/tools/live_env.sh
B3=~/src/inkling-research/omlx-base-e45a; B4=~/src/inkling-research/omlx-base-e48a; O4=~/src/inkling-research/omlx-084-env/bin/omlx
export ROTATE=1 RUNS=2
OUT=~/src/inkling-research/ab-port084b-chat $R/tools/ab_host.sh 4 "prod:OMLX_BASE=$B3" "port:OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4"
OUT=~/src/inkling-research/ab-port084b-edit CB_ARGS="--prompts edit --max-tokens 4096" $R/tools/ab_host.sh 4 "prod:OMLX_BASE=$B3" "port:OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4"
