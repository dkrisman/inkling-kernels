"""Batch-aware pieces for oMLX's batched verify forward (INKLING_BATCH_KERNELS=loop,attn).

From 12 requests production hands the batch to oMLX's own batched MTP, where this repo's single-sequence
kernels step aside and oMLX's batch paths run (profile: at 16 requests the loop controllers cost ~9 ms
and sliding attention ~9 ms per forward).

  loop   the loop controllers' messages (Inkling2Layer._pre / _post_attn -> _mix_messages_normed): oMLX runs
         them with its BF16 kernels up to 16 rows (_COMPILED_MAX_TOKENS) and with per-row FP32 matmuls above,
         a limit meant for long prefill chunks. A batched verify forward has B sequences of at most 16 rows
         each, so it takes the BF16 kernels too: they put every row on its own grid slot (each row's values
         do not depend on the rows beside it), which is the arithmetic a request verified alone gets.
         No gain: off, kept for the record.
  attn   oMLX's batched decode attention with one threadgroup for all rows of a verify block, sharing the
         K/V tile (batchattn.py): bit-identical to oMLX's kernel, about a third faster per visit.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("inkling_kernels")
PARTS = set(p for p in os.environ.get("INKLING_BATCH_KERNELS", "").split(",") if p)
STATS = {"loop": 0, "attn": 0}


def install() -> bool:
    if not PARTS:
        return False
    from omlx.patches.inkling2 import kernels as KN
    from omlx.patches.inkling2 import model as M
    done = []
    if "loop" in PARTS and not getattr(M._mix_messages_normed, "_ik_batch", False):
        orig = M._mix_messages_normed

        def mix_messages_normed(mixed, messages, m0, n, down, gain_forget, norm_w, norm_eps, dtype,
                                want_f32=False, bf16_weights=None):
            if (bf16_weights is not None and norm_w is not None and mixed.ndim == 4 and mixed.shape[0] > 1
                    and mixed.shape[1] <= M._COMPILED_MAX_TOKENS
                    and mixed.shape[0] * mixed.shape[1] > M._COMPILED_MAX_TOKENS
                    and KN.loop_messages_supported(mixed, messages)):
                STATS["loop"] += 1
                down_t, gf_t = bf16_weights
                low = KN.loop_message_down_bf16(mixed, messages, down_t, m0)
                gates = KN.loop_message_gates_bf16(low, gf_t)
                return KN.loop_message_outputs(gates, mixed, messages, m0, n, norm_w, norm_eps, dtype, want_f32)
            return orig(mixed, messages, m0, n, down, gain_forget, norm_w, norm_eps, dtype,
                        want_f32=want_f32, bf16_weights=bf16_weights)

        mix_messages_normed._ik_batch = True
        M._mix_messages_normed = mix_messages_normed
        done.append("loop")
    if "attn" in PARTS and hasattr(KN, "_flash_decode"):
        # oMLX 0.8.5 rewrote the decode kernel batchattn edits and verifies blocks with its own shared-tile variants
        log.warning("inkling-kernels: batch attention steps aside: oMLX's shared-tile verify kernel is in this version")
    elif "attn" in PARTS and not getattr(KN.gqa_flash_decode_attention, "_ik_batch", False):
        import batchattn
        orig_attn = KN.gqa_flash_decode_attention

        def gqa_flash_decode_attention(q, k, v, rel, sink, *, scale, window, left_padding=None):
            if batchattn.ok(q, k):
                STATS["attn"] += 1
                return batchattn.attention(q, k, v, rel, sink, scale=scale, window=window, left_padding=left_padding)
            return orig_attn(q, k, v, rel, sink, scale=scale, window=window, left_padding=left_padding)

        gqa_flash_decode_attention._ik_batch = True
        KN.gqa_flash_decode_attention = gqa_flash_decode_attention
        done.append("attn")
    if done:
        extra = ""
        if "attn" in done:
            import batchattn
            if batchattn.FULL_CHUNK:
                extra = f" (full-attention key chunk {batchattn.FULL_CHUNK})"
        log.warning("inkling-kernels: batch kernels for oMLX's batched forward: %s%s", ",".join(done), extra)
    return bool(done)
