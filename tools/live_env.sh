# The launcher's environment (examples/omlx-inkling.sh), for benches and side servers:
#   source tools/live_env.sh      (then run decode_bench.py, chaincost.py, tests/test_depthgate.py ...)
# Keep in step with the launcher. Kernel list for --kernels / INKLING_KERNELS: $LIVE_KERNELS.
# INKLING_GATE, INKLING_DRAFT*, INKLING_COPY_K, INKLING_DSPARK_WEIGHTS and INKLING_DRAFT_SHORTLIST
# only matter in a server (the MTP cycle); the standalone benches ignore them.
# oMLX install production runs (0.8.5 since 5 Dec; 0.8.4 before); side.sh starts OMLX_BIN, Python tools use OMLX_PY.
# Elsewhere: OMLX_BIN=/path/to/venv/bin/omlx before sourcing (OMLX_PY defaults to the python beside it).
_ik_repo=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)
[ -z "${OMLX_BIN:-}" ] && [ -x "$HOME/.local/share/omlx-0.8.5/bin/omlx" ] && OMLX_BIN=$HOME/.local/share/omlx-0.8.5/bin/omlx
export OMLX_BIN=${OMLX_BIN:-$(command -v omlx)}
export OMLX_PY=${OMLX_PY:-$(dirname "$OMLX_BIN")/python}
export LIVE_KERNELS=loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap
export MLX_MAX_OPS_PER_BUFFER=1000 MLX_MAX_MB_PER_BUFFER=4000
export INKLING_OVERLAP_EARLY=1,2
export INKLING_ATTNFUSE_ATTN=omlx INKLING_VATTN_ATTN=omlx
export INKLING_MOE_FAST=1 INKLING_MOE_DD_FAST=1 INKLING_MOE_DD=x
export INKLING_PREPROJ_A2=1 INKLING_FULLPROJ_A2=3 INKLING_MOE_K1N=1 INKLING_MOE_K1G=2
export INKLING_POSTMIX_OPROJ=1 INKLING_POSTMIX_PR_BF16=1 INKLING_MOE_K2E_HALF=4 INKLING_HOST_DIET=1
export INKLING_LAYER0_FUSE=1 INKLING_HEAD2=4096
export INKLING_LOOPMIX_UPS=4 INKLING_LOOPMIX_UPS_MODE=t
export INKLING_ATTNFUSE_EPI2_SP=4 INKLING_ATTNFUSE_EPI2_TG=256 INKLING_MOE_K1G_V2=1 INKLING_MOE_K2E_V3=1
export INKLING_CONC=cycles:8:2 INKLING_CONC_SHARED=4 INKLING_CONC_BATCH=5 INKLING_EXPERT_PAD=300 INKLING_CONC_BATCH_PREDRAFT=1 INKLING_BATCH_KERNELS=attn INKLING_EXPERT_SPLITK=1 INKLING_EXPERT_SPLITK_MIN=128 INKLING_EXPERT_SPLITK_FUSE=1 INKLING_ROWMM_SPLITK=1 INKLING_PROJ_FUSE=1 INKLING_BATCH_ATTN_FULL_CHUNK=256 INKLING_DRAFT_BATCH=1 INKLING_DRAFT_VEC=1 INKLING_DRAFT_ATTN=1 INKLING_ACCEPT_BATCH=1 INKLING_ROWMM_KERNEL=1 INKLING_PROJ_WIDE=48 INKLING_DRAFT_HOST=1 INKLING_RAGGED_WRITE=1 INKLING_NATIVE_PREDRAFT=1   # cycles:4:2 before
export INKLING_DRAFT=fuse,head4,fold8,layers4,accept INKLING_COPY_K=7 INKLING_ACCEPT_BLOCK=1 INKLING_GATE=full
export INKLING_GATE_SCORE=lpq INKLING_GATE_HMAX=2.78 INKLING_GATE_H3MAX=2.23
# Drafter checkpoints (README: where to get them), each used only if present. INKLING_WEIGHTS: their folder.
_ik_w=${INKLING_WEIGHTS:-$HOME/models-intuit}
# One checkpoint for every prompt (the retrained drafter; before: Intuit's, with the retrained trunk routed for 1,024+ token prompts).
[ -f "$_ik_w/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors" ] && export INKLING_DSPARK_WEIGHTS="Inkling-2-Mini=$_ik_w/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors"
export INKLING_DRAFT_SHORTLIST="$_ik_repo/data/draft-shortlist-32768.npy"
