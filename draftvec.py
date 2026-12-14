"""Vectorized ring writes in oMLX's batched DSpark draft (INKLING_DRAFT_VEC=1).

oMLX 0.8.4's ``DFlashDrafter._draft_batched`` writes each request's new context rows into the cohort's rings one
request at a time: per draft, one index array and one position scatter per request, and in every drafter layer one key
and one value scatter per request (at 32 requests and 4 layers ~290 small ops and as many host calls per step, which
left ~20 ms of drafting per 32-request step). Here the same function is rebuilt from oMLX's source with those loops
replaced by one scatter each over flat (request, slot, source row) index arrays: the same slots get the same values
(a request's new rows never share a slot: n <= ring_slots < capacity), so the rings, positions and drafts are
unchanged. The source substitutions are asserted, so another oMLX version fails loudly at install (0.8.6rc2 moved
the block size and the attention call into methods of their own: both forms are listed).

Installed at interpreter start from omlx_hook/sitecustomize.py, before draftw.py and draftbatch.py wrap the method.
bpredraft.py's adopt also commits all requests' drafts with one async_eval when this is on. With INKLING_DRAFT_ATTN=1
the rebuilt function also attends through draftattn.py's kernel instead of concatenating ring and block keys for
MLX's SDPA.
"""
from __future__ import annotations

import ast
import inspect
import logging
import os
import textwrap

log = logging.getLogger("inkling_kernels")
ON = os.environ.get("INKLING_DRAFT_VEC", "") not in ("", "0")

_SUBS = [
    ("""        write_slots = [
            mx.array([(b + j) % capacity for j in range(n)], dtype=mx.int32)
            for b, n in zip(bases, lengths)
        ]
""", """        # draftvec.py: flat (request, source row, slot, position) lists for one scatter each
        _wr = [i for i, n in enumerate(lengths) for _ in range(n)]
        _wj = [j for n in lengths for j in range(n)]
        _ws = [(b + j) % capacity for b, n in zip(bases, lengths) for j in range(n)]
        _wp = [b + j for b, n in zip(bases, lengths) for j in range(n)]
        if _wr:
            _wr_a = mx.array(_wr, dtype=mx.int32)
            _wj_a = mx.array(_wj, dtype=mx.int32)
            _ws_a = mx.array(_ws, dtype=mx.int32)
            # MLX scatters [request, :, slot, :] only through a flat view: rows ((request * H + h) * capacity + slot)
            _wh = model.layers[0].self_attn.n_kv_heads
            _wf_a = ((_wr_a[:, None] * _wh + mx.arange(_wh, dtype=mx.int32)[None, :]) * capacity
                     + _ws_a[:, None]).reshape(-1)
"""),
    ("""        for index, (b, n, slots_b) in enumerate(zip(bases, lengths, write_slots)):
            if not n:
                continue
            pos[index, slots_b] = mx.arange(b, b + n, dtype=mx.int32)
""", """        if _wr:
            pos[_wr_a, _ws_a] = mx.array(_wp, dtype=mx.int32)
"""),
    ("""            for index, (n, slots_b) in enumerate(zip(lengths, write_slots)):
                if not n:
                    continue
                ring_keys[index, :, slots_b, :] = ctx_keys[index, :, :n, :]
                ring_values[index, :, slots_b, :] = ctx_values[index, :, :n, :]
""", """            if _wr and not _ik_defer:
                _wd = ring_keys.shape[-1]
                _rk = ring_keys.reshape(-1, _wd)
                _rk[_wf_a] = ctx_keys[_wr_a, :, _wj_a, :].reshape(-1, _wd)
                ring_keys = _rk.reshape(ring_keys.shape)
                _rv = ring_values.reshape(-1, ring_values.shape[-1])
                _rv[_wf_a] = ctx_values[_wr_a, :, _wj_a, :].reshape(-1, ring_values.shape[-1])
                ring_values = _rv.reshape(ring_values.shape)
            if _ik_defer:   # written at adopt, in place; attention reads these rows instead of the ring slots
                _ik_ck.append(ctx_keys)
                _ik_cv.append(ctx_values)
"""),
    # the block attention: oMLX up to 0.8.6rc1 concatenates and calls MLX's SDPA in place; from 0.8.6rc2 the same
    # call sits in DFlashDrafter._block_attention (a fused kernel there for blocks wider than the fixed one)
    [("""            keys = mx.concatenate([ring_keys, prop_keys], axis=2)
            values = mx.concatenate([ring_values, prop_values], axis=2)
            attended = mx.fast.scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=attn.scale,
                mask=mask,
                sinks=getattr(attn, "attention_sink_bias", None),
            )
""", """            # draftattn.py, INKLING_DRAFT_ATTN: the ring and block keys read in place, one K/V tile per KV head
            if _IK_ATTN and not self.causal and not self.query_windows and queries.dtype == mx.bfloat16:
                if _ik_defer:
                    attended = _ik_attend(queries, ring_keys, ring_values, prop_keys, prop_values, float(attn.scale),
                                          _ik_ring_ok, getattr(attn, "attention_sink_bias", None), None, None,
                                          ctx_keys, ctx_values, _ik_ovalid)
                else:
                    attended = _ik_attend(queries, ring_keys, ring_values, prop_keys, prop_values, float(attn.scale),
                                          ring_valid, getattr(attn, "attention_sink_bias", None))
            else:
                keys = mx.concatenate([ring_keys, prop_keys], axis=2)
                values = mx.concatenate([ring_values, prop_values], axis=2)
                attended = mx.fast.scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    scale=attn.scale,
                    mask=mask,
                    sinks=getattr(attn, "attention_sink_bias", None),
                )
"""), ("""            attended = self._block_attention(
                attn, queries, ring_keys, ring_values, prop_keys, prop_values, mask
            )
""", """            # draftattn.py, INKLING_DRAFT_ATTN: the ring and block keys read in place, one K/V tile per KV head;
            # a block wider than the fixed one (a drafter that sizes its verifies) stays with oMLX's own kernel
            if (_IK_ATTN and not self.causal and not self.query_windows and queries.dtype == mx.bfloat16
                    and block <= getattr(self, "fixed_block", block)):
                if _ik_defer:
                    attended = _ik_attend(queries, ring_keys, ring_values, prop_keys, prop_values, float(attn.scale),
                                          _ik_ring_ok, getattr(attn, "attention_sink_bias", None), None, None,
                                          ctx_keys, ctx_values, _ik_ovalid)
                else:
                    attended = _ik_attend(queries, ring_keys, ring_values, prop_keys, prop_values, float(attn.scale),
                                          ring_valid, getattr(attn, "attention_sink_bias", None))
            else:
                attended = self._block_attention(
                    attn, queries, ring_keys, ring_values, prop_keys, prop_values, mask
                )
""")],
    ("""        new_keys, new_values = [], []
""", """        # INKLING_DRAFT_DEFER: a predraft leaves the rings alone; adopt writes its rows in place
        _ik_defer = bool(_IK_DEFER and _IK_ATTN and not commit and _wr and not self.causal
                         and not self.query_windows and h.dtype == mx.bfloat16)
        if _ik_defer:
            _ik_written = mx.zeros(pos.shape, dtype=mx.bool_)
            _ik_written[_wr_a, _ws_a] = True
            _ik_ring_ok = ring_valid & ~_ik_written
            _ik_j = mx.arange(width, dtype=mx.int32)[None, :]
            _ik_p = base_arr[:, None] + _ik_j
            _ik_ovalid = ((_ik_j < mx.array(lengths, dtype=mx.int32)[:, None]) & (_ik_p < totals[:, None])
                          & (_ik_p >= (totals - slots)[:, None]))
            _ik_ck, _ik_cv = [], []
        new_keys, new_values = [], []
"""),
    ("""                contexts=[h_ctx[i : i + 1, :n] for i, n in enumerate(lengths)],
            )
""", """                contexts=[h_ctx[i : i + 1, :n] for i, n in enumerate(lengths)],
            )
            if _ik_defer:
                self._predraft._ik_rows = (_ik_ck, _ik_cv, _wf_a, _wr_a, _wj_a)
"""),
    # INKLING_DRAFT_BLOCK: batched drafts run a shorter block (anchor + fewer masks; the rings and capacity keep
    # the drafter's block_size). From 0.8.6rc2 oMLX picks the block in DFlashDrafter._next_block.
    [("""        block = self.block_size
""", """        block = min(self.block_size, _IK_BLOCK) if (_IK_BLOCK and len(rows) > 1) else self.block_size
"""), ("""        block = self._next_block([state for state, *_ in rows])
""", """        block = self._next_block([state for state, *_ in rows])
        if _IK_BLOCK and len(rows) > 1:
            block = min(block, _IK_BLOCK)
""")],
]


def build(DR=None):
    """oMLX's _draft_batched with the vectorized writes (a function to set on DFlashDrafter)."""
    if DR is None:
        from omlx.speculative.dflash import drafter as DR
    src = inspect.getsource(DR)
    tree = ast.parse(src)
    fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "DFlashDrafter":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_draft_batched":
                    fn = ast.get_source_segment(src, item, padded=True)
    assert fn is not None, "DFlashDrafter._draft_batched not found"
    for sub in _SUBS:
        forms = sub if isinstance(sub, list) else [sub]   # a list: the same step as oMLX's versions write it
        hits = [(old, new) for old, new in forms if fn.count(old) == 1]
        assert len(hits) == 1, forms[0][0]
        fn = fn.replace(*hits[0])
    assert "write_slots" not in fn.replace("write_slots = None", ""), "write_slots still used"
    import draftattn
    DR.__dict__["_ik_attend"] = draftattn.attend
    DR.__dict__["_IK_ATTN"] = draftattn.ON
    DR.__dict__["_IK_DEFER"] = os.environ.get("INKLING_DRAFT_DEFER", "") not in ("", "0")
    DR.__dict__["_IK_BLOCK"] = int(os.environ.get("INKLING_DRAFT_BLOCK", "0") or 0)
    ns = {}
    import __future__
    code = compile(textwrap.dedent(fn), "<draftvec _draft_batched>", "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, DR.__dict__, ns)
    f = ns["_draft_batched"]
    f._ik_vec = True
    return f


def install() -> bool:
    if not ON:
        return False
    from omlx.speculative.dflash import drafter as DR
    if getattr(DR.DFlashDrafter._draft_batched, "_ik_vec", False):
        return True
    DR.DFlashDrafter._draft_batched = build(DR)
    log.warning("inkling-kernels: drafter ring writes as one scatter per layer in batched drafts")
    return True
