#!/bin/bash
R=~/src/inkling-research/port-084; source ~/src/inkling-kernels/tools/live_env.sh
B3=~/src/inkling-research/omlx-base-e45a; B4=~/src/inkling-research/omlx-base-e48a; B5=~/src/inkling-research/omlx-base-e48b
O4=~/src/inkling-research/omlx-084-env/bin/omlx; O4b=~/src/inkling-research/omlx-084-mlx0324-env/bin/omlx
OUT=~/src/inkling-research/ab-port084-mlx ROTATE=1 RUNS=2 $R/tools/ab_host.sh 3 "prod:OMLX_BASE=$B3" "port325:OMLX_BIN=$O4 SIDE_REPO=$R OMLX_BASE=$B4" "port324:OMLX_BIN=$O4b SIDE_REPO=$R OMLX_BASE=$B5"
