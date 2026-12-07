"""Prefetch the next layer visit's attention weights into the system-level cache while the
experts run (experiment).

The routed experts read ~67 MB per 3-row verify visit at ~600-700 GB/s in the chain: the GPU's
memory system has slack during their ramp and drain. The next visit's first weight-heavy kernel
(preproj / fullproj kernel A: ~21 MB of 8-bit in_proj) does not depend on anything but the
weights, so a "touch" kernel that streams those weights beside K1 (or K2) can leave them in the
system-level cache (~64-96 MB), and kernel A then reads them at cache speed.

The touch kernel reads every 16 bytes of its buffers and writes one word only if an impossible
XOR pattern shows up (so the loads are not dead). It is encoded right after K1 (``INKLING_PREFETCH
_AT=k1``: K2's input depends on it, so it runs beside K1) or after K2 (``=k2``: beside K2).
Values are untouched: bit-identical outputs.
"""

from __future__ import annotations

import os

import mlx.core as mx

import moe

AT = os.environ.get("INKLING_PREFETCH_AT", "k1")          # k1 | k2 | split
WHAT = os.environ.get("INKLING_PREFETCH_WHAT", "a")       # a (kernel A weights) | ao (+ o_proj)
NTG = int(os.environ.get("INKLING_PREFETCH_NTG", "64"))   # threadgroups
TG = int(os.environ.get("INKLING_PREFETCH_TG", "256"))
STATS = {"touch": 0}

_SRC = """
    uint gid = thread_position_in_grid.x;
    uint grid = threads_per_grid.x;
    uint4 acc = uint4(0);
    const device uint4* p0 = (const device uint4*)b0;
    const device uint4* p1 = (const device uint4*)b1;
    const device uint4* p2 = (const device uint4*)b2;
    for (uint i = gid; i < N0; i += grid) acc ^= p0[i];
    for (uint i = gid; i < N1; i += grid) acc ^= p1[i];
    for (uint i = gid; i < N2; i += grid) acc ^= p2[i];
    if (acc.x == 0x9e3779b9u && acc.y == 0x7f4a7c15u && acc.z == 0x85ebca6bu) out[0] = acc.w;
"""

_touch = mx.fast.metal_kernel(
    name="inkling_touch3",
    input_names=["b0", "b1", "b2"],
    output_names=["out"],
    source=_SRC,
)


def _bufs(layer):
    """Arrays the visit's first weight-heavy kernels read."""
    fp = layer.__dict__.get("_fullproj")
    if fp is not None:
        a = [fp["w"], fp["ws"], fp["wb"]]
    else:
        p = layer.attn.in_proj
        a = [p.weight, p.scales, p.biases]
    if "o" in WHAT:
        o = layer.attn.o_proj
        a += [o.weight, o.scales, o.biases]
    return a


def _touch_list(arrs):
    outs = []
    for i in range(0, len(arrs), 3):
        group = arrs[i:i + 3]
        ns = [x.nbytes // 16 for x in group] + [0] * (3 - len(group))
        group = group + [group[0]] * (3 - len(group))
        outs.append(_touch(
            inputs=group,
            template=[("N0", ns[0]), ("N1", ns[1]), ("N2", ns[2])],
            grid=(NTG * TG, 1, 1),
            threadgroup=(TG, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.uint32],
        )[0])
    return outs


_MODEL = {"tm": None}


def _next_bufs():
    import overlap
    v = overlap._STATE["visit"]
    tm = _MODEL["tm"]
    if v < 0 or tm is None or v + 1 >= len(tm._schedule):
        return None
    return tm.__dict__["_prefetch_bufs"][tm._schedule[v + 1][0]]


def _hook_k1(act):
    bufs = _next_bufs()
    if bufs is None:
        return act
    STATS["touch"] += 1
    t = _touch_list(list(bufs))
    return mx.depends([act], t)[0]


def _hook_k2(out):
    bufs = _next_bufs()
    if bufs is None:
        return out
    STATS["touch"] += 1
    t = _touch_list(list(bufs))
    return mx.depends([out], t)[0]


def install_text_model(text_model) -> int:
    """Needs overlap (its visit counter) and moe. Install after fullproj (reads its buffers)."""
    if not getattr(text_model.args, "loop_config", None) or os.environ.get("INKLING_PREFETCH") == "0":
        return 0
    for x in [x for L in text_model.layers for x in _bufs(L)]:
        if x.nbytes % 16:
            return 0
    object.__setattr__(text_model, "_prefetch_bufs", [tuple(_bufs(L)) for L in text_model.layers])
    _MODEL["tm"] = text_model
    if AT == "k2":
        moe.K2_HOOK = _hook_k2
    else:
        moe.K1_HOOK = _hook_k1
    return len(text_model.layers)


def install(model) -> int:
    return install_text_model(model.model)
