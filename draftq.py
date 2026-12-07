"""Lighter DSpark drafter for Inkling 2 (opt-in: INKLING_DRAFT=layers4,fold8,head4).

Every MTP cycle the DSpark drafter reads ~1 GB of weights on the GPU between two verify
forwards (target LM head 8-bit ~0.49 GB, draft layers 8-bit ~0.26 GB, Markov fold matrix
[V, 256] BF16 ~0.10 GB per draft step), and that time sits on the critical path. These
options shrink the reads. They change only the proposals: the target verifies every draft
and acceptance uses the drafter's own probabilities, so output stays exact.

- layers4: draft layer projections at 4-bit (oMLX loads them at 8-bit).
- fold8:   the folded Markov matrix at 8-bit affine (quantized_matmul instead of a BF16 gemv).
- head4:   a 4-bit copy of the target LM head used only for draft logits (+0.26 GB memory).

Applied at interpreter start (before the drafter loads) by omlx_hook/sitecustomize.py.
"""

from __future__ import annotations

import logging

import mlx.core as mx

log = logging.getLogger("inkling_kernels")


def activate(opts: str) -> list[str]:
    from omlx.patches.inkling2 import dspark as D

    on = [o for o in opts.split(",") if o]
    if "layers4" in on:
        D._DRAFT_QUANT.update({"group_size": 64, "bits": 4})

    if "fold8" in on:
        H = D.Inkling2MarkovHead
        orig_fold = H.fold

        def fold(self, lm_head):
            orig_fold(self, lm_head)
            wq, sc, bi = mx.quantize(self._fold_weight, group_size=64, bits=8)
            mx.eval(wq, sc, bi)
            self._fold_q = (wq, sc, bi)
            self._fold_weight = None   # free the BF16 copy

        def apply_step_logits(self, base_logits, prev_tokens):
            # stock Inkling2MarkovHead.apply_step_logits with the fold matmul quantized
            state = self._state
            dtype = state.dtype
            inputs = mx.concatenate(
                [
                    state,
                    self.markov_w1(prev_tokens.reshape(-1)).astype(dtype),
                    self._hidden[:, self._step].astype(dtype),
                    self._rows_f.astype(dtype),
                ],
                axis=-1,
            )
            proj = self.rnn_proj(inputs).astype(mx.float32)
            r = self.rank
            gate = mx.sigmoid(proj[:, :r]).astype(dtype)
            kept = (gate * state).astype(dtype)
            blend = ((1.0 - gate) * mx.tanh(proj[:, r:2 * r]).astype(dtype)).astype(dtype)
            self._state = kept + blend
            latent = mx.tanh(proj[:, 2 * r:]).astype(dtype)
            wq, sc, bi = self._fold_q
            bias = mx.quantized_matmul(latent, wq, sc, bi, transpose=True, group_size=64, bits=8) + self._fold_bias
            self._step += 1
            logits = base_logits.astype(mx.float32) + bias.astype(mx.float32)
            if self._softcap:
                logits = mx.tanh(logits / self._softcap) * self._softcap
            if self._vocab_bias is not None:
                logits = logits + self._vocab_bias
            return logits

        H.fold = fold
        H.apply_step_logits = apply_step_logits

    if "head4" in on:
        M = D.Inkling2DSparkModel
        orig_bind = M.bind

        def bind(self, target):
            out = orig_bind(self, target)
            head = target.lm_head
            if hasattr(head, "scales"):
                w = mx.dequantize(head.weight, head.scales, head.get("biases"), head.group_size, head.bits,
                                  mode=getattr(head, "mode", "affine"))
            else:
                w = head.weight
            w4, s4, b4 = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=4)
            mx.eval(w4, s4, b4)
            del w
            object.__setattr__(self, "_head_q", (w4, s4, b4, 64, 4, "affine"))   # draftshort.py
            object.__setattr__(head, "_ik_head4", (w4, s4, b4, 64, 4))           # head2.py screens with the same copy
            self._lm_head_fn = lambda hidden: mx.quantized_matmul(
                hidden, w4, s4, b4, transpose=True, group_size=64, bits=4)
            return out

        M.bind = bind
    log.warning("inkling-kernels: draft options %s", ",".join(on))
    return on
