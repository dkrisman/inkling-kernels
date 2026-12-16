#!/bin/bash
# oMLX 0.8.5 (or 0.8.4) with the inkling-kernels hook: the configuration every published number was measured with
# (on 0.8.5).
#   OMLX_BIN=~/omlx-0.8.5/bin/omlx examples/omlx-inkling.sh [extra omlx serve arguments]
# Unset INKLING_KERNELS (or drop the PYTHONPATH line) to run stock oMLX. Every switch below is
# described in README.md and, with its measurement, in NOTES.md.
REPO=$(cd "$(dirname "$0")/.." && pwd)
OMLX_BIN=${OMLX_BIN:-$(command -v omlx)}
WEIGHTS=${INKLING_WEIGHTS:-$HOME/models-intuit}

# The hook: omlx_hook/sitecustomize.py runs at interpreter start and patches oMLX on each Inkling
# model's first forward.
export PYTHONPATH="$REPO/omlx_hook${PYTHONPATH:+:$PYTHONPATH}"

# Verify-forward kernels (batch 1, blocks of up to 16 rows; anything else falls back to oMLX's own path).
export INKLING_KERNELS="loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"
export INKLING_MOE_DD=x INKLING_MOE_FAST=1 INKLING_MOE_DD_FAST=1 INKLING_MOE_K1N=1 INKLING_MOE_K1G=2
export INKLING_MOE_K2E_HALF=4 INKLING_MOE_K1G_V2=1 INKLING_MOE_K2E_V3=1
export INKLING_PREPROJ_A2=1 INKLING_FULLPROJ_A2=3 INKLING_POSTMIX_OPROJ=1 INKLING_POSTMIX_PR_BF16=1
export INKLING_ATTNFUSE_ATTN=omlx INKLING_VATTN_ATTN=omlx INKLING_ATTNFUSE_EPI2_SP=4 INKLING_ATTNFUSE_EPI2_TG=256
export INKLING_LOOPMIX_UPS=4 INKLING_LOOPMIX_UPS_MODE=t INKLING_LAYER0_FUSE=1 INKLING_HOST_DIET=1
export INKLING_OVERLAP_EARLY=1,2

# The speculative cycle: drafter tail, exact acceptance kernels, two-stage LM head, per-cycle depth gate.
export INKLING_DRAFT="fuse,head4,fold8,layers4,accept" INKLING_ACCEPT_BLOCK=1 INKLING_HEAD2=4096
export INKLING_GATE=full INKLING_GATE_SCORE=lpq INKLING_GATE_HMAX=2.78 INKLING_GATE_H3MAX=2.23
export INKLING_COPY_K=7
export INKLING_DRAFT_SHORTLIST="$REPO/data/draft-shortlist-32768.npy"

# Drafter checkpoint, used only if present (README: where to get it). One checkpoint for every prompt.
_d="$WEIGHTS/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors"
[ -f "$_d" ] && export INKLING_DSPARK_WEIGHTS="Inkling-2-Mini=$_d"

# Concurrent requests: each request's whole cycle on one of eight lane threads, up to 2 cycles per step; 4+
# requests verify together in shared forwards (each on its own cache), groups taking turns;
# from 5 requests, oMLX's own batched MTP, with mid-sized batches' experts padded onto its
# batched path.
export INKLING_CONC=cycles:8:2 INKLING_CONC_SHARED=4 INKLING_CONC_BATCH=5 INKLING_EXPERT_PAD=300

# The batched path (5+ requests): the next blocks drafted before acceptance is read, a shared-tile
# verify attention kernel with 256-key full-attention chunks, split-K experts,
# split-K router and loop-message matmuls, fused 8-bit attention projections, the fused drafter
# tail with sparse q for batched drafts, batched drafts without per-request ops, a drafter
# attention kernel and batched acceptance; the one-kernel router matmul, wide-row in_proj and fewer
# host ops per batched draft.
export INKLING_CONC_BATCH_PREDRAFT=1 INKLING_BATCH_KERNELS=attn INKLING_BATCH_ATTN_FULL_CHUNK=256
export INKLING_EXPERT_SPLITK=1 INKLING_EXPERT_SPLITK_MIN=128 INKLING_EXPERT_SPLITK_FUSE=1
export INKLING_ROWMM_SPLITK=1 INKLING_PROJ_FUSE=1
export INKLING_DRAFT_BATCH=1 INKLING_DRAFT_VEC=1 INKLING_DRAFT_ATTN=1 INKLING_ACCEPT_BATCH=1
export INKLING_ROWMM_KERNEL=1 INKLING_PROJ_WIDE=48 INKLING_DRAFT_HOST=1
# oMLX 0.8.5: ragged sliding-window rows written with one scatter (steps aside on 0.8.4). On 0.8.5 the batch
# attention kernel (INKLING_BATCH_KERNELS=attn) steps aside for oMLX's own shared-tile verify.
export INKLING_RAGGED_WRITE=1
# oMLX 0.8.5: its own batched predraft, which it leaves off for the DSpark drafter, with that gate lifted on batched steps;
# it takes the place of INKLING_CONC_BATCH_PREDRAFT there (steps aside on 0.8.4, where bpredraft runs).
export INKLING_NATIVE_PREDRAFT=1

# Optional, off here: long contexts (README, "Long contexts"). A 4-bit packed KV cache for the full-attention
# layers of requests from 8,192 prompt tokens, which is not exact, and two prompt-cache changes that only change
# what is stored. Uncomment the three lines to run them as the author does.
# export INKLING_KERNELS="$INKLING_KERNELS,kvpack" INKLING_KV_FORMAT=fit4 INKLING_KV_PACK_MIN=8192
# export INKLING_KV_SHORT=exact INKLING_KV_SPLIT=all INKLING_KV_CHUNK=auto
# export INKLING_STORE_TAIL=1 INKLING_SNAP_EVERY=8 INKLING_SNAP_EARLY=4,5,6,7

# MLX command-buffer sizes: fewer GPU idle gaps between buffers. 600 MB holds one layer visit's expert
# weights; a larger cap decodes no faster and slows the prefill of long prompts.
export MLX_MAX_OPS_PER_BUFFER=1000 MLX_MAX_MB_PER_BUFFER=600
# Optional, off here: every prompt's prefill under MLX's own 50 MB cap, so the raised cap applies to decoding
# only. Uncached prompts: first token 5-13% sooner, 9-16 GB less at the peak of long ones. Needs MLX 0.32.
# export INKLING_PREFILL_BUF_MB=50
# Optional, off here: requests that wait together with a few hundred uncached tokens each share one prefill
# forward. Four 500-token prompts started together: the slowest first token 0.82 s instead of 0.94 s; longer
# prompts and decoding unchanged; each request's cache is bit-identical to its own prefill. That is
# on a server doing little else: beside long conversations in prefill it costs a few tenths of a second per
# request instead, so leave it off for a mixed load.
# export INKLING_PACK_PREFILL=1
# Optional, off here: a chat request joins the scheduler step that is about to start instead of waiting out a
# whole one. First token of a cached request beside two to four running ones 0.19-0.27 s instead of
# 0.32-0.49 s, throughput unchanged. It checks oMLX's request path at start and stays off if a
# release changed it.
# export INKLING_JOIN_FAST=1
# Optional, off here: a request that joins one to three running ones is taken into the lanes as it is; the
# running requests keep their draft state and caches instead of being restarted together. First token of a
# cached request beside 1 / 2 / 3 running ones 0.11 / 0.15 / 0.18 s instead of 0.14 / 0.19 / 0.27 s (with the
# line above), and replies stay closer to a single request's. It needs INKLING_CONC=cycles and leaves a
# join that makes five or more requests to oMLX. INKLING_JOIN_DIRECT=all takes those too: beside 4 / 8 / 12
# running requests 0.25 / 0.29 / 0.36 s instead of 0.32 / 0.34 / 0.42 s.
# export INKLING_JOIN_DIRECT=1
# Optional, off here: when a request joins a decoding batch or leaves it, the batch's sliding-window states are
# written once into a buffer with room (oMLX allocates them up to three times) and MLX's buffer pool is kept, up to
# 16 GB (INKLING_JOIN_SETTLE_POOL_MB), where oMLX empties it around every join. A short cached request's first
# token beside 4 / 8 / 12 running ones: 0.19 / 0.23 / 0.28 s instead of 0.25 / 0.29 / 0.35 s; the process's memory
# peak under load is about 7 GB higher. It needs INKLING_CONC.
# export INKLING_JOIN_SETTLE=1
# Optional, off here: =all also keeps the buffers a join or a leaving row retires (up to 8 GB,
# INKLING_JOIN_SETTLE_KEEP_MB) and writes the next ones into them in place: a join's cache extend beside eight
# requests 6.5 ms instead of 50; the peak under load is another 6-10 GB higher.
# export INKLING_JOIN_SETTLE=all
# Optional, off here: a batch of requests at temperature 0 and sampled ones together keeps the one host read and
# the batched predraft, where oMLX runs it row by row (49-56 ms a cycle beside eight requests instead of 36).
# It needs INKLING_NATIVE_PREDRAFT=1 and INKLING_DRAFT_BATCH=1.
# export INKLING_NATIVE_MIXED=1
# Optional, off here: a request's first block is drafted from its prompt, without the one-token forward oMLX
# starts every request with: a short request's first token beside one to three running ones 0.04-0.06 s sooner,
# 0.01-0.03 s beside four and more. It needs INKLING_CONC and the block drafter.
# Open: in soaks, recall on prompts of 150k tokens and more missed more often with it (14% of the turns against
# 8.5%, not established), so leave it off where conversations grow that long.
# export INKLING_START_DIRECT=1

# Loopback only. Set the model's MTP to fixed depth 2 once (README, "Install"). Up to 32 requests at once
# (oMLX's default is 8; the flag is saved to oMLX's settings).
exec "$OMLX_BIN" serve --host 127.0.0.1 --port "${PORT:-8000}" --max-concurrent-requests 32 "$@"
