#!/bin/bash
# Inkling 2 Small, standalone (no server): component costs in the chain and batched verify forwards per arm (E76).
#   GPULOCK_WHO=small research/small/profile.sh OUTDIR [chain] [batch]
# chain: chaincost.py on Small, stock oMLX, 1-row decode steps and 3-row verify blocks (ctx 1,024).
# batch: fable_bxr.py --modes batch at B = $BS ([B, 3] and [B, 1] on a merged cache), one process per arm (oMLX traces the
#        batched forward once per shape, so a switch must not flip inside a process; E70's pitfall).
# Only one Small process at a time: two copies would not fit (2 x 318 GiB). Each process settles MLX's pool at exit.
if [ -z "${GPULOCK_HELD:-}" ]; then exec $HOME/src/inkling-kernels/tools/gpulock.py run --who "${GPULOCK_WHO:-unnamed}" --note "small profile $*" --eta "${GPULOCK_ETA:-60}" -- "$0" "$@"; fi
R=$HOME/src/inkling-kernels; OUT=$1; shift; mkdir -p $OUT; cd $R
source tools/live_env.sh
for v in $(env | grep -o '^INKLING_[A-Z0-9_]*'); do unset $v; done
export INKLING_MODEL=Inkling-2-Small-oQ4e
PARTS=${*:-chain batch}
BS=${BS:-8,16,32}
TARGETS=${TARGETS:-routes,linear,qlin,qkvpost,resfused,conv,moeconv,dynconv,route,router,topk,attn,longattn,sdpad,lmhead,append,output,unitrms,norm}
agx() { echo "AGXResource $(ioclasscount AGXResource | tail -1)"; }
if [[ " $PARTS " == *" chain "* ]]; then
  for rows in 1 3; do
    echo "##### chaincost rows $rows ($(date +%H:%M:%S))"; agx
    $OMLX_PY -I chaincost.py --kernels "" --rows $rows --rounds ${ROUNDS:-2} --blocks ${BLOCKS:-40} --tiny 2 \
      --targets $TARGETS > $OUT/chain-r$rows.txt 2>&1
    grep -v "^r[0-9]" $OUT/chain-r$rows.txt | tail -30
  done
fi
if [[ " $PARTS " == *" batch "* ]]; then
  for arm in "stock|3 1|" "attn|3|INKLING_BATCH_KERNELS=attn" \
             "fused|3 1|INKLING_EXPERT_SPLITK=1 INKLING_EXPERT_SPLITK_MIN=128 INKLING_EXPERT_SPLITK_FUSE=1" \
             "all|3|INKLING_BATCH_KERNELS=attn INKLING_EXPERT_SPLITK=1 INKLING_EXPERT_SPLITK_MIN=128 INKLING_EXPERT_SPLITK_FUSE=1"; do
    IFS='|' read -r name rowlist envs <<< "$arm"
    for b in ${BS//,/ }; do
      for rows in $rowlist; do   # 3: a batched verify block (MTP depth 2); 1: plain batched decode (MTP parked)
        echo "##### batch $name B=$b rows $rows: $envs ($(date +%H:%M:%S))"; agx
        env $envs $OMLX_PY -I tools/fable_bxr.py --b $b --rows $rows --modes batch --steps ${STEPS:-40} > $OUT/batch-$name-b$b-r$rows.txt 2>&1
        grep "RESULT\|split-K\|batch kernels\|Error\|rror:" $OUT/batch-$name-b$b-r$rows.txt | sed 's/.*WARNING - //' | tail -3
      done
    done
  done
fi
agx
