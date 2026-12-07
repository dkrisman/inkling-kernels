"""Shared verify forward: several requests' verify blocks in ONE forward, each on its own cache.

Under INKLING_CONC=cycles each request runs its own verify forward on its own thread and MLX stream
. At 4 requests that is four forwards that each stream every weight. Here the requests' blocks
(any widths; the rows of request b are contiguous) run as one forward:

  row-wise, over all B*W rows at once     embedding, attention-residual mixes, loop controllers, the
                                          input projections (kernel A2), gate + o_proj, mlp_norm,
                                          router, the experts (moe_dd K1W/K2X: each distinct expert's
                                          weights read once for every request), readout, LM head
  per request, on that request's cache    the attention input epilogue (short convs from its states,
                                          clips, rel; the sliding visits' window append), attention
  per request, inside shared kernels      the post-attention and MLP short convs: postmix PR/P1 and K2X
                                          take one state per request and a per-row table
                                          (postmix._rag_conv, moe_dd.k2x_conv_rag)

Nothing in a request's arithmetic depends on the other requests' rows, so each request's logits, drafter
taps and cache are those of its own verify forward (test_sharedfwd.py checks this bit for bit), except that
the expert kernels differ by block size: 2-4 rows alone run K1G, a shared block K1W, which differ in rare
one-ulp flips. Rollback
stays per request: every cache gets the same `_omlx_verify_xp` windows a single-request verify leaves.

A visit whose fast path does not apply (a window buffer about to grow, a piece without a
sequence-aware kernel) runs per request with the ordinary layer call on that request's rows.

  verify(model, inputs [B, W] or [B 1-D blocks], caches, capture_ids) -> [(logits [1, w, V], hidden, None, captured)] * B
mirrors B calls of batch_generator._call_backbone_captured(model, inputs[b:b+1], caches[b], 1, capture_ids).
"""
from __future__ import annotations

import os

import mlx.core as mx

STATS = {"forwards": 0, "sliding": 0, "full": 0, "per_request": 0, "post_per_request": 0}
EVERY = int(os.environ.get("INKLING_OVERLAP_EVERY", "4"))
_SKIP = set(os.environ.get("SHAREDFWD_SKIP", "").split(","))   # debugging: sl (loop sliding visits), s, f, post
EARLY = frozenset(int(x) for x in os.environ.get("INKLING_OVERLAP_EARLY", "").split(",") if x)


def _rows(x, seg, b):
    r0, w = seg[b]
    return x[:, r0:r0 + w]


def _zeros_if_none(s, shape):
    return mx.zeros(shape, dtype=mx.float32) if s is None else s


def _per_request(layer, h, blocks, cs, bank, taus, seg):
    """The ordinary layer call per request on its rows (fallback)."""
    STATS["per_request"] += 1
    n0 = len(blocks)
    hs, new = [], []
    for b in range(len(seg)):
        bl = [_rows(x, seg, b) for x in blocks]
        bk = None if bank is None else ([_rows(x, seg, b) for x in bank[0]], _rows(bank[1], seg, b))
        hs.append(layer(_rows(h, seg, b), bl, cache=cs[b], bank=bk, tau=None if taus is None else taus[b]))
        if len(bl) > n0:
            new.append(bl[n0])
    if new:
        blocks.append(mx.concatenate(new, axis=1))
    return mx.concatenate(hs, axis=1)


def _post(layer, out, gate, h, blocks, s2s, s3s, messages, seg):
    """Shared post (postmix.post_shared), else the compiled per-request post. Returns (h, [s2 windows],
    [s3 windows])."""
    import postmix
    widths = [w for _, w in seg]
    r = None if "post" in _SKIP else postmix.post_shared(layer, out, gate, h, blocks, mx.concatenate(s2s, axis=0),
                            mx.concatenate(s3s, axis=0), messages, widths)
    if r is not None:
        return r
    STATS["post_per_request"] += 1
    post = layer.__dict__["_post_exact"]
    hs, s2o, s3o = [], [], []
    for b, (r0, w) in enumerate(seg):
        msg = None if messages is None else _rows(messages, seg, b)
        hb, s2, s3 = post(out[:, :, r0:r0 + w], _rows(gate, seg, b), _rows(h, seg, b),
                          [_rows(x, seg, b) for x in blocks], s2s[b], s3s[b], msg)
        hs.append(hb)
        s2o.append(s2)
        s3o.append(s3)
    return mx.concatenate(hs, axis=1), s2o, s3o


def _sliding(layer, h, blocks, cs, bank, seg):
    """A sliding-window visit: attnfuse's host-diet fast path with the epilogue and attention per request."""
    import attnfuse as AF
    import preproj
    if not (AF.HOST_DIET and AF.ENABLED):
        return None
    af = layer.__dict__.get("_af_fast")
    if af is None or not all(2 <= w <= AF._MAX_LEN for _, w in seg) or h.dtype != mx.bfloat16:
        return None
    AF._init_diet()
    if not AF._ROW_EXACT():
        return None
    (dkv, hq, hkv, d, dr, c0, c1, c2, c3, c4, nrows, rel_ext, win_sz, conv_k, scale,
     k_conv, v_conv, q_scale, r_scale, rel_proj, pp_consts, conv_k_m1, is_boundary,
     loop_msg, grid_x, tpl_cache) = af
    hidden = h.shape[-1]
    states, buffers = [], []
    for c in cs:
        if c[0] is not None or c[1] is None:
            return None
        state = c[1]
        buffer = AF._WIN._buffer(state)
        kb = buffer.keys
        w = seg[len(states)][1]
        if not (state.window == win_sz and kb is not None and buffer.n + w <= buffer.capacity
                and not any(buffer.pads) and kb.dtype == mx.bfloat16 and kb.shape[0] == 1):
            return None
        states.append(state)
        buffers.append(buffer)
    STATS["sliding"] += 1
    messages = loop_msg(*bank) if bank is not None else None
    if AF._MIXA_ON and AF._MIXA_MOD.ok(layer, h, blocks, messages):
        y, h_n = AF._MIXA_MOD.project(layer, h, blocks)
    else:
        xq, xk, xv, h_n = preproj.attn_inputs(layer, h, blocks, messages)
        y = preproj.project_a(layer, xq, xk, xv)
    base = AF._WIN.CONV
    outs, kxps, vxps, s2s, s3s = [], [], [], [], []
    for b in range(len(seg)):
        w = seg[b][1]
        hql = hq * w
        state, buffer = states[b], buffers[b]
        c_list = state.cache
        s0 = _zeros_if_none(c_list[base], (1, conv_k_m1, dkv))
        s1 = _zeros_if_none(c_list[base + 1], (1, conv_k_m1, dkv))
        s2s.append(_zeros_if_none(c_list[base + 2], (1, conv_k_m1, hidden)))
        s3s.append(_zeros_if_none(c_list[base + 3], (1, conv_k_m1, hidden)))
        kb, vb = buffer.keys, buffer.values
        nold = buffer.n
        first = AF._WIN._floor_tile(nold - (win_sz - 1))
        S = nold + w - first
        prm = mx.array([S, first, nold, buffer.capacity], dtype=mx.int32)
        yb = _rows(y, seg, b)
        if AF._EPI2_SP > 0:
            tg_sp = AF._EPI2_TG
            tkey = (w, AF._EPI2_SP, tg_sp)
            tpl = tpl_cache.get(tkey)
            if tpl is None:
                tpl = [("L", w), ("NROWS", nrows), ("TG", tg_sp), ("C0", c0), ("C1", c1), ("C2", c2),
                       ("C4", c4), ("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr), ("R", rel_ext),
                       ("W", win_sz), ("DKV", dkv), ("KC", conv_k), ("SPLITS", AF._EPI2_SP)]
                tpl_cache[tkey] = tpl
            qo, so, mask, kxp, vxp = AF._epi_sp(
                inputs=[yb, k_conv, v_conv, s0, s1, q_scale, r_scale, rel_proj, pp_consts, kb, vb, prm],
                template=tpl, grid=((hq + 2 * hkv + hq * AF._EPI2_SP) * tg_sp, 1, 1), threadgroup=(tg_sp, 1, 1),
                output_shapes=[(1, hql, 1, d), (hql,), (1, hql, 1, S),
                               (1, conv_k_m1 + w, dkv), (1, conv_k_m1 + w, dkv)],
                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.float32, mx.float32])
        else:
            tpl = tpl_cache.get(w)
            if tpl is None:
                tpl = [("L", w), ("NROWS", nrows), ("TG", AF._BTG), ("C0", c0), ("C1", c1), ("C2", c2),
                       ("C4", c4), ("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr), ("R", rel_ext),
                       ("W", win_sz), ("DKV", dkv), ("KC", conv_k)]
                tpl_cache[w] = tpl
            qo, so, mask, kxp, vxp = AF._epi(
                inputs=[yb, k_conv, v_conv, s0, s1, q_scale, r_scale, rel_proj, pp_consts, kb, vb, prm],
                template=tpl, grid=(grid_x, 1, 1), threadgroup=(AF._BTG, 1, 1),
                output_shapes=[(1, hql, 1, d), (hql,), (1, hql, 1, S),
                               (1, conv_k_m1 + w, dkv), (1, conv_k_m1 + w, dkv)],
                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.float32, mx.float32])
        # the window append happened inside the kernel: publish the new extent (attnfuse's fast path)
        c_list[0] = c_list[1] = buffer.view = None
        nnew = nold + w
        buffer.n = nnew
        AF._WIN._publish(state, buffer)
        kd, vd = mx.depends([c_list[0], c_list[1]], [qo])
        c_list[0], c_list[1] = kd, vd
        buffer.view = kd
        kview = kb[:, :, first:nnew]
        vview = vb[:, :, first:nnew]
        if AF._ATTN == "omlx":
            out = AF._SDPA_DECODE(qo, kview, vview, scale, mask=mask, sinks=so)
        elif AF._ATTN == "gqa":
            out = AF._GQA_ATTN(qo, kview, vview, mask, so, scale)
        else:
            out = mx.fast.scaled_dot_product_attention(qo, kview, vview, scale=scale, mask=mask, sinks=so)
        outs.append(out.reshape(1, hq, w, d))
        kxps.append(kxp)
        vxps.append(vxp)
    out = mx.concatenate(outs, axis=2)
    if is_boundary:
        blocks.append(h_n)
    gate = y[..., c3:c4]
    hn, s2o, s3o = _post(layer, out, gate, h, blocks, s2s, s3s, messages, seg)
    for b in range(len(seg)):
        c_list = states[b].cache
        padded = (kxps[b], vxps[b], s2o[b], s3o[b])
        states[b]._omlx_verify_xp = dict(enumerate(padded))
        for slot, window in enumerate(padded):
            c_list[base + slot] = window[:, -conv_k_m1:]
    return hn


def _full(layer, h, blocks, cs, bank, taus, seg):
    """A full-attention visit: fullproj's projection over all rows, its epilogue and attention per request."""
    import fullproj
    from omlx.patches.inkling2 import model as M
    if not (fullproj.ENABLED and fullproj.supported(layer, h.shape[1], h.dtype)
            and all(x.dtype == mx.float32 for x in blocks)):
        return None
    for c in cs:
        if c[0] is None or c[1] is None:
            return None
    STATS["full"] += 1
    a = layer.attn
    hidden = h.shape[-1]
    km1 = layer._conv_k - 1
    messages = layer.loop_message(*bank) if bank is not None else None
    q_in = layer.attn_input
    if "_rms_scale" in getattr(q_in, "__dict__", {}):
        mixed, h_n = __import__("attnres").attn_res_rms(blocks, h, q_in.query, q_in._rms_scale)
    else:
        h_n = M._unit_rms(h.astype(mx.float32))
        mixed = layer.attn_input(blocks, h_n)
    xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]
    if messages is not None:
        xq, xk, xv = M._mix_messages(mx.stack([xq, xk, xv]), messages[:, :, :3].transpose(2, 0, 1, 3),
                                     fullproj._LW(layer)[0][:3], fullproj._LW(layer)[1][:3])
    kinds = {w >= fullproj.A2_MIN for _, w in seg}
    if len(kinds) == 1:
        y = fullproj.project_rows(layer, xq, xk, xv, seq_rows=seg[0][1])
    else:   # kernel A2 for some requests, kernel A for others: each request's rows as it would run alone
        y = mx.concatenate([fullproj.project_rows(layer, _rows(xq, seg, b), _rows(xk, seg, b), _rows(xv, seg, b),
                                                  seq_rows=seg[b][1]) for b in range(len(seg))], axis=1)
    outs, kss, vss, s2s, s3s = [], [], [], [], []
    for b in range(len(seg)):
        kv, conv = cs[b]
        s0 = _zeros_if_none(conv[0], (1, km1, a.dkv))
        s1 = _zeros_if_none(conv[1], (1, km1, a.dkv))
        s2s.append(_zeros_if_none(conv[2], (1, km1, hidden)))
        s3s.append(_zeros_if_none(conv[3], (1, km1, hidden)))
        q, k, v, rel, _, sink, ks, vs = fullproj.epilogue(layer, _rows(y, seg, b), s0, s1, taus[b])
        outs.append(a.attend(q, k, v, rel, sink, kv, conv))
        kss.append(ks)
        vss.append(vs)
    out = mx.concatenate(outs, axis=2)
    if layer.is_boundary:
        blocks.append(h_n)
    q_end, r_end, gate_end = a._cuts
    gate = y[..., r_end:gate_end]
    hn, s2o, s3o = _post(layer, out, gate, h, blocks, s2s, s3s, messages, seg)
    for b in range(len(seg)):
        conv = cs[b][1]
        padded = (kss[b], vss[b], s2o[b], s3o[b])
        conv._omlx_verify_xp = dict(enumerate(padded))
        for slot, window in enumerate(padded):
            conv[slot] = window[:, -km1:]
    return hn


def _visit(layer, h, blocks, cs, bank, taus, seg):
    if _SKIP != {""} and (("s" in _SKIP and layer.sliding) or ("f" in _SKIP and not layer.sliding)
                          or ("sl" in _SKIP and layer.sliding and bank is not None)):
        return _per_request(layer, h, blocks, cs, bank, taus, seg)
    if layer.sliding:
        out = _sliding(layer, h, blocks, cs, bank, seg)
    else:
        out = _full(layer, h, blocks, cs, bank, taus, seg)
    return out if out is not None else _per_request(layer, h, blocks, cs, bank, taus, seg)


def text_forward(model, tokens, seg, caches, capture):
    """Inkling2TextModel's forward (overlap's host-diet loop) for the requests' rows (tokens [1, L], seg their
    (start, width)): [1, L, H] out."""
    from omlx.patches.inkling2 import model as M
    tm = model.model
    if tm._reference_visits:
        raise ValueError("sharedfwd: LoopCD reference visits are not supported")
    h = tm.embed_norm(tm.embed(tokens))
    order = tm._visit_order()
    visits = [tm.visit_caches(c) for c in caches]
    core = tm._core_start
    blocks: list = []
    prelude = bank = taus = None
    for visit, (idx, loop_pass) in enumerate(order):
        layer = tm.layers[idx]
        if idx == core:
            if prelude is None:
                prelude = (h, list(blocks))
            else:
                bank = (blocks[len(prelude[1]) + 1:], M._unit_rms(h.astype(mx.float32)))
                h, blocks = prelude[0], list(prelude[1])
        if visit in capture:
            capture[visit] = h
        cs = [v[visit] for v in visits]
        if not layer.sliding and taus is None:
            taus = [layer.attn.log_tau(c[0], w) for c, (_, w) in zip(cs, seg)]
        h = _visit(layer, h, blocks, cs, bank if loop_pass else None, None if layer.sliding else taus, seg)
        v1 = visit + 1
        if EVERY > 0 and (v1 % EVERY == 0 or v1 in EARLY):
            mx.async_eval(h)
    x_out = tm.final_input(blocks, M._unit_rms(h.astype(mx.float32)))[:, :, 0]
    out = M._norm(tm.norm, x_out).astype(h.dtype)
    if len(order) in capture:
        capture[len(order)] = out
    return out


def owner_of(model):
    """The Inkling Model under oMLX's wrappers (VLMModelAdapter ...): the object with logits_from_hidden."""
    owner, seen = model, set()
    while not hasattr(owner, "logits_from_hidden") and id(owner) not in seen:
        seen.add(id(owner))
        for attr in ("_language_model", "language_model", "_vlm_model", "model", "_model"):
            inner = getattr(owner, attr, None)
            if inner is not None and inner is not owner:
                owner = inner
                break
    return owner


def verify(model, inputs, caches, capture_ids=None, head: bool = True):
    """Requests' verify blocks on their own caches in one forward. inputs: [B, W] or a list of B 1-D token
    arrays (any widths). Returns per request (logits [1, w, V], hidden [1, w, H], None, captured or None), as
    _call_backbone_captured would. head=False: no LM head (logits None), and returns (results, all hidden
    rows [1, L, H], segments) for a caller that runs its own head."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    if isinstance(inputs, mx.array):
        blocks = [inputs[b] for b in range(int(inputs.shape[0]))]
    else:
        blocks = [x if isinstance(x, mx.array) else mx.array(x) for x in inputs]
    nb = len(blocks)
    if len(caches) != nb:
        raise ValueError(f"sharedfwd: {nb} blocks, {len(caches)} caches")
    seg, r0 = [], 0
    for x in blocks:
        w = int(x.shape[-1])
        seg.append((r0, w))
        r0 += w
    tokens = mx.concatenate([x.reshape(-1) for x in blocks]).reshape(1, r0)
    STATS["forwards"] += 1
    capture = {int(i): None for i in capture_ids or ()}
    bg._rollback_mod.set_undo_armed(True)
    bg._set_verify_qmm_armed(True, row_exact=bg._row_exact_verify(model))
    owner = owner_of(model)
    try:
        h = text_forward(owner, tokens, seg, caches, capture)
        logits = owner.logits_from_hidden(h) if head else None
    finally:
        bg._set_verify_qmm_armed(False)
        bg._rollback_mod.set_undo_armed(False)
    res = []
    for b in range(nb):
        caps = [_rows(capture[int(i)], seg, b) for i in capture_ids] if capture_ids else None
        res.append((None if logits is None else _rows(logits, seg, b), _rows(h, seg, b), None, caps))
    if not head:
        return res, h, seg
    return res
