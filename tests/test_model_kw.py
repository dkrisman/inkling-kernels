#!/usr/bin/env python3
"""prefillbuf.py and overlap.py wrap oMLX's Inkling2TextModel.__call__: keywords a later oMLX passes to it (a
prefill chunk's `skip_logits`) must reach oMLX's own forward, and a tree whose prefill runs several requests'
chunks in one forward through a layer method of its own (`_packed_call`) gets the same evaluation per visit.
CPU only: oMLX's forward and layer call are replaced by recorders before the modules install over them.

  $OMLX_PY -I tests/test_model_kw.py
"""
import os
import sys
import types
from pathlib import Path

os.environ["INKLING_PREFILL_BUF_MB"] = "50"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
from omlx.patches.inkling2 import model as M  # noqa: E402

bad = total = 0
seen = []


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


def model_recorder(self, inputs, cache, input_embeddings, capture, **kw):
    seen.append(dict(what="model", width=int(inputs.shape[1]), kw=dict(kw)))
    h = mx.zeros((1, inputs.shape[1], 4))
    for step in getattr(self, "steps", ()):
        h = step(self, h)
    return h


def layer_recorder(self, h, blocks, cache=None, bank=None, tau=None):
    seen.append(dict(what="layer"))
    return h + 1


def packed_recorder(self, h, blocks, row_caches, spans, bank=None, tau=None):
    seen.append(dict(what="packed", spans=spans, tau=tau))
    return h + 2


stock = (M.Inkling2TextModel.__call__, M.Inkling2Layer.__call__, M.Inkling2Layer.__dict__.get("_packed_call"))
try:
    M.Inkling2TextModel.__call__ = model_recorder
    M.Inkling2Layer.__call__ = layer_recorder
    M.Inkling2Layer._packed_call = packed_recorder                 # as a tree with packed prefill has it
    import prefillbuf  # noqa: E402

    prefillbuf.activate()
    call, layer, packed = M.Inkling2TextModel.__call__, M.Inkling2Layer.__call__, M.Inkling2Layer._packed_call
    check("prefillbuf wraps the forward, the layer call and the packed layer call",
          call is not model_recorder and layer is not layer_recorder and packed is not packed_recorder)
    me = types.SimpleNamespace(steps=())
    wide, narrow = mx.zeros((1, 40), dtype=mx.int32), mx.zeros((1, 8), dtype=mx.int32)

    seen.clear()
    call(me, wide, None, None, {}, skip_logits=True)
    call(me, narrow, None, None, {}, skip_logits=True)
    check("prefillbuf: a keyword of a later oMLX reaches oMLX's forward, wide and narrow",
          [s["kw"] for s in seen] == [{"skip_logits": True}] * 2)
    seen.clear()
    call(me, wide, None, None, {})
    check("prefillbuf: no keyword, none added", seen[0]["kw"] == {})

    before = dict(prefillbuf.STATS)
    me.steps = (lambda self, h: layer(self, h, []), lambda self, h: packed(self, h, [], [[None]], ((0, 40),), tau=3))
    seen.clear()
    out = call(me, wide, None, None, {}, skip_logits=True)
    mx.eval(out)
    check("prefillbuf: inside a wide forward the layer call and the packed layer call are each evaluated",
          prefillbuf.STATS["evals"] - before["evals"] == 2 and [s["what"] for s in seen] == ["model", "layer", "packed"]
          and seen[2]["spans"] == ((0, 40),) and seen[2]["tau"] == 3 and float(out[0, 0, 0]) == 3.0)
    before = dict(prefillbuf.STATS)
    call(me, narrow, None, None, {})
    packed(me, mx.zeros((1, 8, 4)), [], [[None]], ((0, 8),))
    check("prefillbuf: a narrow forward and a packed call outside a wide forward are left alone",
          prefillbuf.STATS["evals"] == before["evals"] and prefillbuf.STATS["forwards"] == before["forwards"])

    import overlap  # noqa: E402

    saved = overlap._ORIG_MODEL
    overlap._ORIG_MODEL = model_recorder
    try:
        me.steps = ()
        seen.clear()
        overlap._model_call(me, wide, None, None, {}, skip_logits=True)
        overlap._model_call(me, narrow, None, None, {})
        check("overlap: a keyword of a later oMLX reaches oMLX's forward, and none is added",
              [s["kw"] for s in seen] == [{"skip_logits": True}, {}])
    finally:
        overlap._ORIG_MODEL = saved
finally:
    M.Inkling2TextModel.__call__, M.Inkling2Layer.__call__ = stock[0], stock[1]
    if stock[2] is None:
        del M.Inkling2Layer._packed_call
    else:
        M.Inkling2Layer._packed_call = stock[2]

print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
