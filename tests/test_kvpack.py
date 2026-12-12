#!/usr/bin/env python3
"""kvpack: the server-side pieces of the packed KV cache, without a server.

  $OMLX_PY -I tests/test_kvpack.py

1. PackedKV.adopt: a plain KVCache becomes a PackedKV in place; class name stays "KVCache"; `keys` / `values` /
   `keys_and_values()` of a packed cache decode to what attention reads (what the prompt cache would write).
2. Batch layers (with oMLX's own BatchKVCache patches applied): a merge without a packed row is oMLX's; with one it
   is a PackedBatch that hands back the rows' own caches; extend of a dense batch by a packed row turns it into a
   PackedBatch; filtering the packed rows away turns it back into a BatchKVCache with the dense rows' contents.
"""
import os
import sys
from pathlib import Path

os.environ["INKLING_KV_FORMAT"] = "fit4"
os.environ["INKLING_KV_PACK_MIN"] = "4096"
import mlx.core as mx  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "omlx_hook")]
import omlx.scheduler  # noqa: E402,F401  (applies oMLX's batch-cache patches, as the server does)
from omlx.patches.inkling2 import model as M  # noqa: E402,F401
import kvcore  # noqa: E402
import kvdisk  # noqa: E402
import kvpack  # noqa: E402
from mlx_lm.models.cache import BatchKVCache, KVCache  # noqa: E402

assert kvpack.install(None) == 1
mx.random.seed(3)
bad = total = 0


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


def dense(n):
    c = KVCache()
    k = mx.random.normal((1, 8, n, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 8, n, 128)).astype(mx.bfloat16)
    c.update_and_fetch(k, v)
    return c, k, v


kc, vc = kvcore.profile("fit4")
c, k, v = dense(6000)
ident = id(c)
kvcore.PackedKV.adopt(c, kc, vc, pack_min=4096, tail=1024)
check("adopt: same object, class PackedKV named KVCache", id(c) == ident and type(c) is kvcore.PackedKV and type(c).__name__ == "KVCache"
      and isinstance(c, KVCache) and not c.packed and c.offset == 6000)
kd, vd = c.keys_and_values()
check("adopt: dense until the next append", bool(mx.array_equal(kd, k) & mx.array_equal(vd, v)))
k2 = mx.random.normal((1, 8, 3, 128)).astype(mx.bfloat16)
c.append(k2, k2)
check("append packs", c.packed and c.P == 6000 - 1024 and c.T == 1027 and c.offset == 6003 and c.__dict__.get("_dk") is None)
kk, vv = c.keys, c.values
kf, vf = c.keys_and_values()
want = mx.concatenate([kc.decode(kc.encode(k[..., :c.P, :])), k[..., c.P:, :], k2], axis=2)
check("keys / values / keys_and_values decode the history", bool(mx.array_equal(kk, want) & mx.array_equal(kf, want)) and vv.shape == (1, 8, 6003, 128)
      and bool(mx.array_equal(vf, vv)))
check("trim", c.trim(5) == 5 and c.offset == 5998 and c.T == 1022)

# the prompt-cache writer's view: block slices decode only their rows, and are a snapshot
kf, vf = c.fetch()
mx.eval(kf, vf)
rk, rv = c.rows()
ok = rk.shape == (1, 8, 5998, 128) and rv.shape == rk.shape and rk.dtype == mx.bfloat16 and len(rk.shape) == 4 and rk.nbytes == kf.nbytes
for a0, b0 in ((0, 2048), (2048, 4096), (4096, 5998), (4900, 5100), (4976, 5998), (5000, 5001), (0, 5998), (5998, 5998), (4096, 9999)):
    ok = ok and bool(mx.array_equal(rk[:, :, a0:b0, :], kf[:, :, a0:b0, :])) and bool(mx.array_equal(rv[:, :, a0:b0, :], vf[:, :, a0:b0, :]))
ok = ok and bool(mx.array_equal(rk[..., 100:200, :], kf[..., 100:200, :])) and bool(mx.array_equal(rk[:, 2:4, 4970:4980], kf[:, 2:4, 4970:4980]))
check("rows(): block slices equal the decoded history", ok)
before = c.fetch()[0][:, :, 4096:5998, :]
mx.eval(before)
for _ in range(300):                                  # appends and a pack event after the snapshot
    c.append(k2[..., :1, :], k2[..., :1, :])
check("rows() is a snapshot", c.P > 4976 and rk.shape[2] == 5998 and bool(mx.array_equal(rk[:, :, 4096:5998, :], before)))
c.trim(300)
from omlx.cache import type_handlers as TH  # noqa: E402

h = TH.KVCacheHandler()
st = h.extract_state(c)                                # install() has routed the serializer (INKLING_KV_STORE=packed)
d = dense(700)[0]
check("oMLX's KVCache handler gets the writer's view of a packed cache, arrays of a dense one", type(st["keys"]) is kvdisk.DiskRows
      and st["offset"] == 5998 and h.get_seq_len(st) == 5998 and type(h.serialize_state(d)[0]) is mx.array)
blocks = [h.slice_state(st, a0, min(a0 + 2048, 5998)) for a0 in range(0, 5998, 2048)]
check("its blocks are records, the last one a container", [str(x["keys"].dtype).split(".")[-1] for x in blocks] == ["uint8", "uint8", "uint16"]
      and blocks[0]["keys"].shape == (1, 8, 2048, kc.nbytes))
back = h.reconstruct_cache(h.concatenate_states(blocks), None)
kf2, vf2 = c.fetch()                                   # c was trimmed to a tail of under 1,024 rows: the restore tops it up
bk, bv = back.fetch()
check("concatenate + reconstruct give the packed cache back", type(back) is kvcore.PackedKV and back.packed and back.T == 1024 and back.offset == 5998
      and bool(mx.array_equal(back.pk[..., :back.P, :], c.pk[..., :back.P, :])) and bool(mx.array_equal(bk, kf2) & mx.array_equal(bv, vf2)),
      f"P {back.P} T {back.T} (live P {c.P} T {c.T})")
dd = dense(5000)[0]
kd, vd = dd.keys_and_values()
sd = h.extract_state(dd)
exact = [h.slice_state(sd, a0, min(a0 + 2048, 5000)) for a0 in range(0, 5000, 2048)]
back = h.reconstruct_cache(h.concatenate_states(exact), None)
check("exact blocks restored outside an Inkling scheduler stay oMLX's dense restore (the handlers serve every model)",
      type(back) is KVCache and back.offset == 5000 and bool(mx.array_equal(back.keys, kd)))
kvpack._TLS.inkling = True                             # what the scheduler wrapper sets for an Inkling model's restore
back = h.reconstruct_cache(h.concatenate_states(exact), None)
kvpack._TLS.inkling = False
check("exact blocks of pack_min rows or more restore packed, with the exact tail", type(back) is kvcore.PackedKV and back.P == 5000 - 1024
      and bool(mx.array_equal(back.tk[..., :1024, :], kd[:, :, 5000 - 1024:, :])))
back = h.reconstruct_cache(h.concatenate_states(exact[:1]), None)
check("fewer rows: oMLX's own dense restore", type(back) is KVCache and back.offset == 2048 and bool(mx.array_equal(back.keys, kd[:, :, :2048, :])))
back = h.reconstruct_cache(h.concatenate_states(blocks[:1]), None)
check("fewer rows of records: a plain KVCache of the decoded rows", type(back) is KVCache and back.offset == 2048
      and bool(mx.array_equal(back.keys, kc.decode(c.pk[..., :2048, :]))))

# oMLX rebinds restored layers to the model's cache classes: a restored packed cache must come through untouched
from omlx.models.vlm import VLMModelAdapter  # noqa: E402

stub = type("Adapter", (), {"make_cache": lambda self: [KVCache(), KVCache()]})()
pk_c = h.reconstruct_cache(h.concatenate_states(blocks), None)
dn_c = dense(300)[0]
out = VLMModelAdapter.restore_cache(stub, [pk_c, dn_c])
check("restore_cache keeps a restored packed cache and rebinds the others", out[0] is pk_c and type(out[1]) is KVCache and out[1].offset == 300)

# the signature patch is in place as soon as kvpack is activated (at hook start, before oMLX sweeps its cache at
# engine start; before that fix it arrived with the first forward and every packed block was dropped at a restart)
from omlx.cache import paged_ssd_cache as PS  # noqa: E402

mgr = type("Manager", (), {"_expected_numerics": None, "_expected_numerics_known": True})()
sig = lambda numerics: PS._cache_compat_signature(model_name="m", num_layers=1, block_size=2048, layer_cache_types=["KVCache"], numerics=numerics)  # noqa: E731
match = PS.PagedSSDCacheManager._signature_numerics_match
check("the server reads untagged blocks and its own profile's, not another profile's", "numerics_match" in kvpack._ORIG
      and match(mgr, sig(None)) and match(mgr, sig("kvpack:fit4+fit4:1")) and not match(mgr, sig("kvpack:nvfp4+nvfp4:1"))
      and not match(mgr, sig("something-else")))

# batch layers
a, ka, _ = dense(300)
b, kb, _ = dense(500)
m = BatchKVCache.merge([a, b])
check("merge of dense rows is oMLX's BatchKVCache", type(m) is BatchKVCache)
p = kvpack.PackedBatch.merge([c])
check("merge with a packed row is a PackedBatch", type(KVCache.merge([a, c])) is kvpack.PackedBatch and type(c.merge([c])) is kvpack.PackedBatch)
m.extend(p)
check("a dense batch extended by a packed row becomes a PackedBatch", type(m) is kvpack.PackedBatch and len(m.rows) == 3 and m.extract(2) is c
      and m.offset.tolist() == [300, 500, 5998] and m.size() == 5998)
r0, r1 = m.extract(0), m.extract(1)
k0, _ = r0.keys_and_values()
k1, _ = r1.keys_and_values()
check("its dense rows keep their contents", r0.offset == 300 and r1.offset == 500 and bool(mx.array_equal(k0, ka) & mx.array_equal(k1, kb)))
check("has_packed", kvpack.has_packed(type("G", (), {"prompt_cache": [m]})()) and not kvpack.has_packed(type("G", (), {"prompt_cache": [a]})()))
m.filter(mx.array([0, 1]))
check("filtering the packed row away gives a BatchKVCache back", type(m) is BatchKVCache and int(m.left_padding.shape[0]) == 2)
e1 = m.extract(1)
k1b, _ = e1.keys_and_values()
check("with the dense rows' contents", e1.offset == 500 and bool(mx.array_equal(k1b, kb)))
q = kvpack.PackedBatch.merge([c, a, b])
oc, oa, ob = c.offset, a.offset, b.offset
from omlx.patches.mlx_lm_mtp import fused_batch as fb  # noqa: E402
with fb._ragged_trim_rows([q], [2, 0, 1], 2):          # accepted 2, 0, 1 of 2 drafts: rows drop 0, 2, 1
    spec = q.__dict__.get("is_speculating", False)
check("oMLX's per-row trim: each row drops its own count, and the batch reads as speculating meanwhile", fb._supports_batch_rollback(q) and spec
      and (c.offset, a.offset, b.offset) == (oc, oa - 2, ob - 1) and "is_speculating" not in q.__dict__)
q = kvpack.PackedBatch.merge([c, a])
q.filter([0])
check("a PackedBatch of one packed row stays one", type(q) is kvpack.PackedBatch and q.extract(0) is c)
c.filter([])
check("singleton filter to nothing empties the cache", c.offset == 0 and not c.packed and c.empty())

# INKLING_KV_SPLIT: a dense request much longer than the rest of its batch is held apart too (no padding to it)
kvpack.SPLIT = 1024
s1, s2, lg = dense(300)[0], dense(500)[0], dense(3000)[0]
klg, _ = lg.keys_and_values()
check("the outlier rule", kvpack._outlier([300, 500, 3000]) and not kvpack._outlier([300, 500, 900]) and not kvpack._outlier([3000, 2600, 300])
      and kvpack._outlier([3000, 300]) and not kvpack._outlier([3000]))
m = KVCache.merge([s1, s2, lg])
check("a merge with a dense outlier holds the rows apart", type(m) is kvpack.PackedBatch and m.extract(2) is lg and m.offset.tolist() == [300, 500, 3000])
check("a merge of similar rows is oMLX's BatchKVCache", type(KVCache.merge([s1, s2])) is BatchKVCache)
m.filter([0, 1])
check("when the outlier leaves, a BatchKVCache again", type(m) is BatchKVCache and m.offset.tolist() == [300, 500])
m2 = BatchKVCache.merge([dense(200)[0], dense(260)[0]])
m3 = BatchKVCache.merge([lg, dense(2900)[0]])
m2.extend(m3)
check("a batch extended by much longer rows holds its rows apart", type(m2) is kvpack.PackedBatch and m2.offset.tolist() == [200, 260, 3000, 2900]
      and bool(mx.array_equal(m2.extract(2).keys_and_values()[0], klg)))
kvpack.SPLIT_ALL = True                 # INKLING_KV_SPLIT=all: every batch holds its rows apart
ma = KVCache.merge([dense(300)[0], dense(320)[0], dense(310)[0]])
check("all: a merge of similar rows holds them apart", type(ma) is kvpack.PackedBatch and ma.offset.tolist() == [300, 320, 310])
ma.filter([0, 2])
check("all: still apart after a row leaves", type(ma) is kvpack.PackedBatch and ma.offset.tolist() == [300, 310])
ma.filter([1])
check("all: one row left is a BatchKVCache", type(ma) is BatchKVCache and ma.offset.tolist() == [310])
kvpack.SPLIT_ALL = False
kvpack.SPLIT = 0
check("off by default", type(KVCache.merge([dense(300)[0], dense(3000)[0]])) is BatchKVCache)
print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
