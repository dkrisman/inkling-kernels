"""Training-mode forward of the Inkling 2 DSpark drafter (research/distill/PLAN.md, phase D0).

Mirrors oMLX's inference path (omlx/speculative/dflash/drafter.py `_draft_batched`,
omlx/patches/inkling2/dspark.py) for many anchors of one sequence at once, differentiably:

  context  taps [T, 4 * 2304] of tokens 0..T-1 (the target's hidden states at layers 5, 23, 41, 48),
           mixed per draft layer (softmax(fuse_weight) + RMS norm), projected by k_proj_ctx / v_proj_ctx,
           k_norm_ctx, RoPE at absolute positions 0..T-1
  block    for anchor position p: [embed(tokens[p]), mask_embed x 7] at positions p..p+7, attending the
           context positions [p - SLOTS, p - 1] (oMLX's ring: the newest window - 1 = 1023) and the whole
           block (non-causal); 3 pre-norm layers; draft_hidden = norm(h)[:, 1:]
  logits   draft position j (token p + 1 + j): lm_head(draft_hidden[:, j]) plus the Markov head's bias
           after step j, the steps teacher-forced with prev tokens tokens[p], tokens[p + 1], ...;
           softcap; padded vocabulary masked

`logits_on(rows)` evaluates the vocabulary rows given (all of them, or a subset for training): the
base logits are W_rows . h and the Markov bias W_rows . hidden_out(latent), i.e. what oMLX's folded
weights compute, left unfolded so that hidden_out stays trainable.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

SLOTS = 1023


def mix_rmsnorm(taps, alpha, weight, eps):
    """oMLX's mix_rmsnorm on [..., 4 * H] rows: float32 weighted sum of the 4 taps, RMS norm."""
    *lead, width = taps.shape
    x = taps.reshape(*lead, 4, width // 4).astype(mx.float32)
    a = mx.softmax(alpha.astype(mx.float32), axis=-1).astype(mx.bfloat16).astype(mx.float32)
    mixed = mx.sum(x * a[:, None], axis=-2)
    return mx.fast.rms_norm(mixed, weight.astype(mx.float32), eps).astype(taps.dtype)


class DraftTrainer:
    """Wraps a bound Inkling2DSparkModel (oMLX) and the target's lm_head / embedding."""

    def __init__(self, model, target):
        self.m = model
        self.cfg = model.config
        text = target.model
        self.embed = lambda t: text.embed_norm(text.embed(t))
        head = target.lm_head
        if isinstance(head, nn.QuantizedLinear):
            w = mx.dequantize(head.weight, head.scales, head.get("biases"), head.group_size, head.bits,
                              mode=getattr(head, "mode", "affine"))
        else:
            w = head.weight
        self.W = mx.stop_gradient(w.astype(mx.bfloat16))          # [V, H], frozen (the target's head)
        self.Wbase = self.W                                        # head for the base logits (qat: 4-bit copy)
        mx.eval(self.W)
        self.V = int(self.W.shape[0])
        self.unpadded = int(getattr(self.cfg, "unpadded_vocab_size", self.V) or self.V)
        self.softcap = float(getattr(self.cfg, "final_logit_softcapping", 0) or 0)

    # -- context -------------------------------------------------------------------------------
    def context_kv(self, taps):
        """Per layer: context keys / values [1, Hkv, T, D] at positions 0..T-1."""
        m, out = self.m, []
        T = taps.shape[0]
        for li, layer in enumerate(m.layers):
            attn = layer.self_attn
            mixed = mix_rmsnorm(taps[None], m.fuse_weight[li], layer.dflare_norm.weight, attn._eps)
            k = attn.k_proj_ctx(mixed).reshape(1, T, attn.n_kv_heads, attn.head_dim)
            v = attn.v_proj_ctx(mixed).reshape(1, T, attn.n_kv_heads, attn.head_dim)
            k = attn.k_norm_ctx(k).transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            out.append((m.rope(k, offset=0), v))
        return out

    # -- block -----------------------------------------------------------------------------------
    def block_hidden(self, ctx, tokens, anchors, T):
        """draft_hidden [nA, 7, H] for anchor positions `anchors` (python list of ints)."""
        m = self.m
        nA, B = len(anchors), self.cfg.block_size
        anc = mx.array(anchors, dtype=mx.int32)
        h = self.embed(mx.take(tokens, anc)[:, None])                         # [nA, 1, H]
        fill = mx.broadcast_to(m.mask_embed.astype(h.dtype), (nA, B - 1, h.shape[-1]))
        h = mx.concatenate([h, fill], axis=1)                                 # [nA, 8, H]
        pos = mx.arange(T, dtype=mx.int32)[None, :]
        valid = (pos >= (anc[:, None] - SLOTS)) & (pos < anc[:, None])        # [nA, T]
        mask = mx.concatenate([valid, mx.ones((nA, B), dtype=mx.bool_)], axis=1)[:, None, None, :]
        for li, layer in enumerate(m.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(h)
            q = attn.q_norm(attn.q_proj(x).reshape(nA, B, attn.n_heads, -1)).transpose(0, 2, 1, 3)
            k = attn.k_norm(attn.k_proj(x).reshape(nA, B, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).reshape(nA, B, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            q = m.rope(q, offset=anc)
            k = m.rope(k, offset=anc)
            ck, cv = ctx[li]
            keys = mx.concatenate([mx.broadcast_to(ck, (nA, *ck.shape[1:])), k], axis=2)
            values = mx.concatenate([mx.broadcast_to(cv, (nA, *cv.shape[1:])), v], axis=2)
            att = mx.fast.scaled_dot_product_attention(q, keys, values, scale=attn.scale, mask=mask)
            att = att.transpose(0, 2, 1, 3).reshape(nA, B, -1)
            h = h + attn.o_proj(att)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return m.norm(h)[:, 1:]

    # -- Markov head -------------------------------------------------------------------------------
    def markov_latents(self, taps, draft_hidden, anchors, prev_tokens, K):
        """The Markov head's per-step output, hidden_out(latent) [nA, K, H] (the folded bias is
        W . this), teacher-forced with prev_tokens [nA, K] (step j's previous token)."""
        mh = self.m.markov_head
        anc = mx.array(anchors, dtype=mx.int32)
        newest = mx.take(taps, anc - 1, axis=0)                               # tap row of token p - 1
        rows_f = mix_rmsnorm(newest, self.m.fuse_weight[-1], mh.dflare_norm.weight, mh._eps)
        dtype = draft_hidden.dtype
        state = mx.zeros((len(anchors), mh.rank), dtype=dtype)
        r = mh.rank
        outs = []
        for j in range(K):
            inp = mx.concatenate([state, mh.markov_w1(prev_tokens[:, j]).astype(dtype),
                                  draft_hidden[:, j].astype(dtype), rows_f.astype(dtype)], axis=-1)
            proj = mh.rnn_proj(inp).astype(mx.float32)
            gate = mx.sigmoid(proj[:, :r]).astype(dtype)
            kept = (gate * state).astype(dtype)
            blend = ((1.0 - gate) * mx.tanh(proj[:, r:2 * r]).astype(dtype)).astype(dtype)
            state = kept + blend
            latent = mx.tanh(proj[:, 2 * r:]).astype(dtype)
            outs.append(mh.hidden_out(latent))
        return mx.stack(outs, axis=1)

    def logits_on(self, draft_hidden, latents, rows=None):
        """Logits [nA, K, |rows|] over vocabulary rows (None: all V)."""
        K = latents.shape[1]
        W = self.W if rows is None else mx.take(self.W, rows, axis=0)
        Wb = W if self.Wbase is self.W else (self.Wbase if rows is None else mx.take(self.Wbase, rows, axis=0))
        base = (draft_hidden[:, :K] @ Wb.T).astype(mx.float32)
        bias = (latents.astype(mx.bfloat16) @ W.T).astype(mx.float32)
        logits = base + bias
        if self.softcap:
            logits = mx.tanh(logits / self.softcap) * self.softcap
        ids = mx.arange(self.V) if rows is None else rows
        return mx.where((ids < self.unpadded)[None, None, :], logits, -mx.inf)

    def enable_qat(self):
        """Train through production's quantization (draftq layers4 + head4): every draft-layer Linear
        runs on its 4-bit group-64 fake-quantized weight with a straight-through gradient, and the base
        logits use a 4-bit copy of the target head. The Markov bias keeps the 8-bit head (production
        folds it at 8 bits). Parameters and the saved layout are unchanged."""
        def fq(w, bits):
            q = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=bits)
            return mx.dequantize(*q, group_size=64, bits=bits)

        class QATLinear(nn.Linear):
            def __call__(self, x):
                w = self.weight
                wq = w + mx.stop_gradient(fq(w, 4).astype(w.dtype) - w)
                y = x @ wq.T.astype(x.dtype)
                return y + self.bias.astype(y.dtype) if "bias" in self else y

        n = 0
        for name, mod in self.m.named_modules():
            if name.startswith("layers.") and type(mod) is nn.Linear:
                mod.__class__ = QATLinear
                n += 1
        self.Wbase = mx.stop_gradient(fq(self.W, 4).astype(mx.bfloat16))
        mx.eval(self.Wbase)
        return n

    def forward(self, taps, tokens, anchors, K=3, rows=None):
        T = taps.shape[0]
        ctx = self.context_kv(taps)
        dh = self.block_hidden(ctx, tokens, anchors, T)
        anc = mx.array(anchors, dtype=mx.int32)
        prev = mx.take(tokens, anc[:, None] + mx.arange(K, dtype=mx.int32)[None, :])
        lat = self.markov_latents(taps, dh, anchors, prev, K)
        return self.logits_on(dh, lat, rows)
