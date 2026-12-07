#!/usr/bin/env python3
"""Wide gate + o_proj (postmix INKLING_OPROJ_WIDE): bit-identical per row to the live <=5-row kernel.

Rows are independent, so the live kernel run on 4-row slices gives each row's reference bits.
  $OMLX_PY -I tests/test_oproj_wide.py
"""
import os
import sys
import types

os.environ["INKLING_OPROJ_WIDE"] = "1"
os.environ["INKLING_OPROJ_WIDE_MAX"] = "16"
sys.path[:0] = [(_root := os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), _root + "/experiments", _root + "/tools", _root + "/tests"]
import mlx.core as mx
import mlx.nn as nn

import postmix

HQ, D, C = 24, 128, 2304
mx.random.seed(0)
p = nn.QuantizedLinear(HQ * D, C, bias=False, group_size=64, bits=8)
p.scales = p.scales.astype(mx.bfloat16); p.biases = p.biases.astype(mx.bfloat16)   # as the model stores them
layer = types.SimpleNamespace(attn=types.SimpleNamespace(o_proj=p))
bad = 0
for L in (5, 6, 8, 10, 12, 16):
    att = (mx.random.normal((1, L, HQ, D)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3)   # strided, as live
    gate = (mx.random.normal((1, L, HQ * D)) * 2).astype(mx.bfloat16)
    y = postmix.gated_oproj(layer, att, gate)
    ref = mx.concatenate([postmix.gated_oproj(layer, att[:, :, i:i + 4], gate[:, i:i + 4]) for i in range(0, L, 4)], axis=1)
    g = gate.astype(mx.float32)
    stock = p((att.transpose(0, 2, 1, 3).reshape(1, L, HQ * D).astype(mx.float32) * mx.sigmoid(g)).astype(mx.bfloat16))
    mx.eval(y, ref, stock)
    diff = int((y != ref).sum().item())
    err = float(mx.abs(y.astype(mx.float32) - stock.astype(mx.float32)).max().item())
    ic = postmix.oproj_wide_ic(L, HQ * D)
    print(f"L={L:2d} IC={ic:4d}: {diff} values differ from the live kernel's rows; max |diff| vs stock {err:.3g}")
    bad += diff
print("PASS" if bad == 0 else "FAIL")
sys.exit(1 if bad else 0)
