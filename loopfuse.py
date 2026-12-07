"""Loop-pass visits: the residual mixes folded into the loop controllers' down projection.

On a loop-pass visit (24 of 48 per forward) each side of the layer runs, before its consumer:

  attention side:  attnres mix (1 threadgroup per row) -> loopmix down -> loopmix up -> kernel A
  MLP side:        postmix P1 (1 threadgroup per row)  -> loopmix down -> loopmix up -> PR

plus a stack copy of the mixed input and a transpose copy of the messages. Here the mix is
recomputed by every down threadgroup of its row (768 threads, the same strides and reduction
order as the kernel it replaces, so the values are identical), and the up kernel reads the
messages in place:

  attention side:  AD (attnres mix + down, n = q, k, v)  -> UP -> kernel A
  MLP side:        PD (P1 + down, n = mlp)               -> UP -> PR

The first down threadgroup of each row writes what the rest of the layer reads (the mix, the
unit-RMS partial sum, P1's residual and conv window). Bit-identical to the path it replaces.
"""

from __future__ import annotations

import os

import mlx.core as mx


def _LW(layer):
    """Loop-controller weights (down, gain_forget) in loopmix's kernel layout when loopmix converted
    them (kept beside the originals, which oMLX's own loop path reads, 0.8.4 and 0.8.5), else the originals."""
    w = layer.__dict__.get("_ik_loop")
    return w if w is not None else (_LW(layer)[0], _LW(layer)[1])

ENABLED = os.environ.get("INKLING_LOOPFUSE", "0") == "1"   # off: slower (see NOTES)
SIDES = set(os.environ.get("INKLING_LOOPFUSE_SIDES", "ad,pd").split(","))
STATS = {"ad": 0, "pd": 0}
_K = {}


def _down_body() -> str:
    """loopmix's down kernel with x read from threadgroup memory (xs) and the message from the
    raw [1, L, NQ, H] messages; nr = (n, row); writes low[n, row, j]."""
    return """
    const device float* mr = msg + ((size_t)row * NQ + n + NOFF) * H;
    float sx = 0.0f, sm = 0.0f;
    for (uint h = tid; h < H; h += TG) {
        float a = xs[h], b = mr[h];
        sx += a * a; sm += b * b;
    }
    sx = simd_sum(sx); sm = simd_sum(sm);
    if (lane == 0) { dred[0][sg] = sx; dred[1][sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tx = 0.0f, tm = 0.0f;
    for (uint i = 0; i < SG; ++i) { tx += dred[0][i]; tm += dred[1][i]; }
    float ix = metal::precise::rsqrt(tx / H + 1e-6f);
    float im = metal::precise::rsqrt(tm / H + 1e-6f);
    const device bfloat* w0 = down_t + (((size_t)(n + NOFF) * R + j) * 2) * H;
    const device bfloat* w1 = w0 + H;
    float dacc = 0.0f;
    for (uint h = part * HP + lane * 4; h < (part + 1) * HP; h += 128) {
        float4 xa = *(threadgroup const float4*)(xs + h);
        float4 ma = *(const device float4*)(mr + h);
        bfloat4 a0 = *(const device bfloat4*)(w0 + h);
        bfloat4 a1 = *(const device bfloat4*)(w1 + h);
        float4 zx = float4(bfloat4(xa * ix));
        float4 zm = float4(bfloat4(ma * im));
        dacc += dot(zx, float4(a0)) + dot(zm, float4(a1));
    }
    dacc = simd_sum(dacc);
    if (SPLIT == 1) {
        if (lane == 0) low[(size_t)nr * R + j] = float(bfloat(dacc));
    } else {
        if (lane == 0) pr[sg] = dacc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && part == 0) {
            float t = 0.0f;
            for (uint i = 0; i < SPLIT; ++i) t += pr[sg + i];
            low[(size_t)nr * R + j] = float(bfloat(t));
        }
    }
"""


_DOWN_HEAD = """
    // grid: (NN * ROWS * R / OPT) threadgroups of TG threads; SPLIT simdgroups per output j.
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint OPT = SG / SPLIT;
    constexpr uint JB = R / OPT;
    constexpr uint HP = H / SPLIT;
    uint nr = tg / JB;
    uint jb = tg % JB;
    uint j = jb * OPT + sg / SPLIT;
    uint part = sg % SPLIT;
    uint n = nr / ROWS;
    uint row = nr % ROWS;
    const bool writer = (jb == 0 && n == 0);
    threadgroup float xs[H];
    threadgroup float dred[2][SG];
    threadgroup float pr[SG];
"""


def _ad_source(nb: int) -> str:
    """attnres.attn_res_rms (Q = 1, same TG) for the row, into xs; then the down projection."""
    ns = nb + 1
    loads = "\n".join(f"        float s{i} = b{i}[base + h];" for i in range(nb))
    loads += f"\n        float s{nb} = pnv[k];"
    dots = "\n".join(f"        acc[{i}] += s{i} * qv;" for i in range(ns))
    mix = " + ".join(f"w[{i}] * s{i}" for i in range(ns))
    return _DOWN_HEAD + f"""
    constexpr uint NS = {ns};
    constexpr uint NPT = H / TG;
    size_t base = (size_t)row * H;
    threadgroup float r0[TG / 32];
    float ss = 0.0f;
    for (uint h = tid; h < H; h += TG) {{ float v = float(p[base + h]); ss += v * v; }}
    ss = simd_sum(ss);
    if (lane == 0) r0[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint jj = 0; jj < TG / 32; ++jj) tot += r0[jj];
    float inv = metal::precise::rsqrt(tot / H + 1e-6f);
    float pnv[NPT];
    {{
        uint k = 0;
        for (uint h = tid; h < H; h += TG, ++k) {{
            pnv[k] = float(p[base + h]) * inv;
            if (writer) pn[base + h] = pnv[k];
        }}
    }}
    float acc[NS];
    for (uint i = 0; i < NS; ++i) acc[i] = 0.0f;
    {{
        uint k = 0;
        for (uint h = tid; h < H; h += TG, ++k) {{
{loads}
            float qv = query[h];
{dots}
        }}
    }}
    threadgroup float red[NS][TG / 32];
    for (uint i = 0; i < NS; ++i) {{
        float v = simd_sum(acc[i]);
        if (lane == 0) red[i][sg] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS];
    for (uint i = 0; i < NS; ++i) {{
        float t = 0.0f;
        for (uint jj = 0; jj < TG / 32; ++jj) t += red[i][jj];
        w[i] = t * scale[0];
    }}
    {{
        float m = -INFINITY;
        for (uint i = 0; i < NS; ++i) m = max(m, w[i]);
        float z = 0.0f;
        for (uint i = 0; i < NS; ++i) {{
            w[i] = metal::exp(w[i] - m);
            z += w[i];
        }}
        for (uint i = 0; i < NS; ++i) w[i] /= z;
    }}
    {{
        uint k = 0;
        for (uint h = tid; h < H; h += TG, ++k) {{
{loads}
            float o = {mix};
            xs[h] = o;
            if (writer) mixed[base + h] = o;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _down_body()


def _pd_source(nb: int) -> str:
    """postmix P1 (NORM false, same TG) for the row, into xs; then the down projection."""
    ns = nb + 1
    srcs = [f"b{i}" for i in range(nb)]
    loads = "".join(f"            s[{i}] = {name}[(size_t)l * H + c];\n" for i, name in enumerate(srcs))
    mix = " + ".join([f"w[{i}] * s[{i}]" for i in range(nb)] + [f"w[{nb}] * pn[k]"])
    return _DOWN_HEAD + f"""
    constexpr uint NPT = H / TG;
    constexpr uint NSG = TG / 32;
    constexpr int P = KC - 1;
    constexpr uint NS = {ns};
    const uint l = row;
    const float cscale = consts[0], ascale = consts[1];
    threadgroup float red[NSG];
    threadgroup float mred[NS][NSG];
    float r[NPT];
    for (uint k = 0; k < NPT; ++k) {{
        const uint c = tid + k * TG;
        float win[KC];
        for (int jj = 0; jj < KC; ++jj) {{
            const int i = (int)l + jj;
            win[jj] = i < P ? st[i * H + c] : float(bfloat(a[(size_t)(i - P) * H + c]));
        }}
        float acc = float(cw[c * KC]) * win[0];
        for (int jj = 1; jj < KC; ++jj) {{
            const float tap = float(cw[c * KC + jj]);
            const float term = tap * win[jj];
            acc = acc + term;
        }}
        const float conv = float(W(acc));
        const float rs = conv + win[KC - 1];
        const float o = rs * cscale;
        float v = float(bfloat(o));
        if (HAS_RES) v = float(hres[(size_t)l * H + c]) + v;
        r[k] = v;
        if (writer) {{
            res[(size_t)l * H + c] = v;
            xp[(size_t)(P + l) * H + c] = win[KC - 1];
            if (l == 0)
                for (int i = 0; i < P; ++i) xp[(size_t)i * H + c] = st[i * H + c];
        }}
    }}
    float ss = 0.0f;
    for (uint k = 0; k < NPT; ++k) ss += r[k] * r[k];
    ss = pm_tg_sum(ss, red, lane, sg, NSG);
    const float inv = metal::precise::rsqrt(ss / H + 1e-6f);
    float pn[NPT];
    for (uint k = 0; k < NPT; ++k) pn[k] = r[k] * inv;
    float d[NS];
    for (uint i = 0; i < NS; ++i) d[i] = 0.0f;
    for (uint k = 0; k < NPT; ++k) {{
        const uint c = tid + k * TG;
        float s[NS];
{loads}        const float qv = query[c];
        for (uint i = 0; i < NS - 1; ++i) d[i] += s[i] * qv;
        d[NS - 1] += pn[k] * qv;
    }}
    for (uint i = 0; i < NS; ++i) {{
        float v = simd_sum(d[i]);
        if (lane == 0) mred[i][sg] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS];
    for (uint i = 0; i < NS; ++i) {{
        float t = 0.0f;
        for (uint jj = 0; jj < NSG; ++jj) t += mred[i][jj];
        w[i] = t * ascale;
    }}
    {{
        float m = -INFINITY;
        for (uint i = 0; i < NS; ++i) m = max(m, w[i]);
        float z = 0.0f;
        for (uint i = 0; i < NS; ++i) {{ w[i] = metal::exp(w[i] - m); z += w[i]; }}
        for (uint i = 0; i < NS; ++i) w[i] /= z;
    }}
    for (uint k = 0; k < NPT; ++k) {{
        const uint c = tid + k * TG;
        float s[NS];
{loads}        const float y = {mix};
        xs[c] = y;
        if (writer) xo[(size_t)l * H + c] = y;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _down_body()


# loopmix's up kernel with x [ROWS, H] shared by the NN controlled inputs and the message read
# from the raw [1, L, NQ, H] messages
_UP_SOURCE = """
    uint gid = thread_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint nr = gid / H;
    uint c = gid % H;
    uint n = nr / ROWS;
    uint row = nr % ROWS;
    threadgroup float lw[R];
    for (uint k = tid; k < R; k += TG) lw[k] = low[(size_t)nr * R + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* gf = gain_forget + (size_t)(n + NOFF) * R * 2 * H;
    float g = 0.0f, f = 0.0f;
    for (uint k = 0; k < R; ++k) {
        float l = lw[k];
        g += l * float(gf[(size_t)k * 2 * H + c]);
        f += l * float(gf[(size_t)k * 2 * H + H + c]);
    }
    const float xv = x[(size_t)row * H + c];
    const float mv = msg[((size_t)row * NQ + n + NOFF) * H + c];
    out[(size_t)nr * H + c] = (1.0f - metal::precise::tanh(f)) * xv + metal::precise::tanh(g) * mv;
"""


def _kernel(kind, nb):
    import postmix
    key = (kind, nb)
    if key not in _K:
        if kind == "ad":
            _K[key] = mx.fast.metal_kernel(
                name=f"ik_loopfuse_ad_{nb}",
                input_names=[*[f"b{i}" for i in range(nb)], "p", "query", "scale", "msg", "down_t"],
                output_names=["low", "mixed", "pn"], source=_ad_source(nb))
        elif kind == "pd":
            _K[key] = mx.fast.metal_kernel(
                name=f"ik_loopfuse_pd_{nb}",
                input_names=["a", "cw", "st", "hres", *[f"b{i}" for i in range(nb)], "query", "consts",
                             "msg", "down_t"],
                output_names=["low", "res", "xp", "xo"], source=_pd_source(nb), header=postmix._HDR)
        else:
            _K[key] = mx.fast.metal_kernel(
                name="ik_loopfuse_up", input_names=["low", "gain_forget", "x", "msg"],
                output_names=["out"], source=_UP_SOURCE)
    return _K[key]


def _geom():
    import loopmix
    return loopmix._DTG, loopmix._SPLIT, loopmix._TG


def _up(low, gf, x, msg, nn, noff, rows, h, r):
    _, _, utg = _geom()
    return _kernel("up", 0)(
        inputs=[low, gf, x, msg],
        template=[("H", h), ("R", r), ("ROWS", rows), ("TG", utg), ("NOFF", noff), ("NQ", msg.shape[2])],
        grid=(nn * rows * h, 1, 1), threadgroup=(utg, 1, 1),
        output_shapes=[(nn, 1, rows, h)], output_dtypes=[mx.float32])[0]


def ok(layer, blocks, h, messages) -> bool:
    import loopmix
    import postmix
    dtg, split, utg = _geom()
    return (ENABLED and messages is not None and h.shape[0] == 1 and messages.ndim == 4
            and messages.shape[2] == 4 and messages.dtype == mx.float32
            and _LW(layer)[0].dtype == mx.bfloat16 and _LW(layer)[0].ndim == 4
            and all(x.dtype == mx.float32 for x in blocks)
            and h.shape[-1] % dtg == 0 and dtg == postmix._TG and h.shape[-1] % utg == 0
            and _LW(layer)[0].shape[1] % (dtg // 32 // split) == 0)


def attn_side(layer, h, blocks, messages):
    """Replaces attnres.attn_res_rms + loop controllers (q, k, v). Returns (xq, xk, xv, h_n)."""
    dtg, split, _ = _geom()
    b, rows, hidden = h.shape
    q_in = layer.attn_input
    down, gf = _LW(layer)[0], _LW(layer)[1]
    r = down.shape[1]
    opt = dtg // 32 // split
    nb = len(blocks)
    STATS["ad"] += 1
    low, mixed, pn = _kernel("ad", nb)(
        inputs=[*blocks, h, q_in.query.reshape(-1), q_in._rms_scale, messages, down],
        template=[("H", hidden), ("R", r), ("ROWS", rows), ("TG", dtg), ("SG", dtg // 32),
                  ("SPLIT", split), ("NOFF", 0), ("NQ", 4)],
        grid=(3 * rows * (r // opt) * dtg, 1, 1), threadgroup=(dtg, 1, 1),
        output_shapes=[(3, rows, r), (1, rows, hidden), (1, rows, hidden)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    out = _up(low, gf, mixed, messages, 3, 0, rows, hidden, r)
    return out[0], out[1], out[2], pn


def mlp_side(layer, a, cw, state, hres, blocks, query, cscale, ascale, messages):
    """Replaces postmix.p1(..., norm=False) + the MLP loop controller.
    Returns (residual, padded window, controlled y [1, L, H] FP32)."""
    dtg, split, _ = _geom()
    _, rows, hidden = a.shape
    down, gf = _LW(layer)[0], _LW(layer)[1]
    r = down.shape[1]
    opt = dtg // 32 // split
    kc = cw.shape[-1]
    has_res = hres is not None
    consts = mx.array([cscale, ascale, 0.0], dtype=mx.float32)
    STATS["pd"] += 1
    low, res, xp, xo = _kernel("pd", len(blocks))(
        inputs=[a, cw, state, hres if has_res else a, *blocks, query, consts, messages, down],
        template=[("H", hidden), ("R", r), ("ROWS", rows), ("TG", dtg), ("SG", dtg // 32),
                  ("SPLIT", split), ("NOFF", 3), ("NQ", 4), ("KC", kc), ("W", cw.dtype),
                  ("HAS_RES", has_res)],
        grid=(rows * (r // opt) * dtg, 1, 1), threadgroup=(dtg, 1, 1),
        output_shapes=[(1, rows, r), (1, rows, hidden), (1, kc - 1 + rows, hidden), (1, rows, hidden)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32])
    y = _up(low, gf, xo, messages, 1, 3, rows, hidden, r)
    return res, xp, y[0]


def _dip_source() -> str:
    """loopmix's down kernel reading x [ROWS, H] (shared by the controlled inputs) and the raw
    messages in place: no stack or transpose copies before it."""
    body = _down_body().replace("float a = xs[h], b = mr[h];", "float a = xr[h], b = mr[h];")
    body = body.replace("float4 xa = *(threadgroup const float4*)(xs + h);", "float4 xa = *(const device float4*)(xr + h);")
    head = _DOWN_HEAD.replace("    threadgroup float xs[H];\n", "")
    return head + "    const device float* xr = x + (size_t)row * H;\n" + body


def down_up(layer, x, messages, nn, noff):
    """loopmix.mix_messages for the controlled inputs [noff, noff + nn) sharing x [1, L, H] FP32,
    with the messages [1, L, 4, H] read in place. Returns [nn, 1, L, H] FP32 (bit-identical)."""
    dtg, split, _ = _geom()
    _, rows, hidden = x.shape
    down, gf = _LW(layer)[0], _LW(layer)[1]
    r = down.shape[1]
    opt = dtg // 32 // split
    if "dip" not in _K:
        _K["dip"] = mx.fast.metal_kernel(name="ik_loopfuse_down_ip", input_names=["x", "msg", "down_t"],
                                         output_names=["low"], source=_dip_source())
    STATS["ip"] = STATS.get("ip", 0) + 1
    low = _K["dip"](
        inputs=[x, messages, down],
        template=[("H", hidden), ("R", r), ("ROWS", rows), ("TG", dtg), ("SG", dtg // 32),
                  ("SPLIT", split), ("NOFF", noff), ("NQ", 4)],
        grid=(nn * rows * (r // opt) * dtg, 1, 1), threadgroup=(dtg, 1, 1),
        output_shapes=[(nn, rows, r)], output_dtypes=[mx.float32])[0]
    return _up(low, gf, x, messages, nn, noff, rows, hidden, r)


INPLACE = os.environ.get("INKLING_LOOPMIX_INPLACE", "0") == "1"   # slower (see NOTES)


def inplace_ok(layer, x, messages) -> bool:
    import loopmix
    dtg, split, utg = _geom()
    return (INPLACE and messages is not None and x.ndim == 3 and x.shape[0] == 1 and x.dtype == mx.float32
            and messages.ndim == 4 and messages.shape[2] == 4 and messages.dtype == mx.float32
            and _LW(layer)[0].dtype == mx.bfloat16 and _LW(layer)[0].ndim == 4
            and x.shape[-1] % dtg == 0 and x.shape[-1] % utg == 0 and x.shape[-1] % 128 == 0
            and _LW(layer)[0].shape[1] % (dtg // 32 // split) == 0)
