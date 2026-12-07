#!/bin/bash
# lanes hardening run 2: test_overlap (thread-local visit counter), then interleaved arms
K=$HOME/src/inkling-kernels; R=$HOME/src/inkling-research/conc-lanes-2; mkdir -p $R
cd $K && source tools/live_env.sh
echo "##### test_overlap"; $HOME/.local/share/omlx-0.8.4/bin/python -I tests/test_overlap.py 2>&1 | tail -6
cd $K/research/conc-lanes
SHORT=1 ./run_conc.sh $R "slice-a:" "lanes2-a:INKLING_CONC=lanes:2" "lanes4-a:INKLING_CONC=lanes:4"
SHORT=0 ./run_conc.sh $R "slice-b:" 
CHECK=1 ./run_conc.sh $R "lanes2-b:INKLING_CONC=lanes:2"
