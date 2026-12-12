#!/usr/bin/env python3
"""omlxcheck.py: the prompt-cache switches and kvpack stay off on an oMLX they were not verified on. No model.

The installed oMLX must pass; copies of its source with one change each must fail in the right way; a switch whose
check fails must leave oMLX unpatched.

  $OMLX_PY -I tests/test_omlxcheck.py
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["INKLING_SNAP_EVERY"] = "8"
os.environ["INKLING_KV_FORMAT"] = "fit4"
os.environ.pop("INKLING_UNVERIFIED_OMLX", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import omlx.cache.prefix_cache as PC  # noqa: E402
import omlx.cache.type_handlers as TH  # noqa: E402
import omlx.scheduler as SCH  # noqa: E402

import kvpack  # noqa: E402
import omlxcheck as oc  # noqa: E402
import snapthin  # noqa: E402
import storetail  # noqa: E402

bad = total = 0
FILES = sorted({n.file for needs in oc.NEEDS.values() for n in needs} | {"_version.py"})
PKG = oc.package_dir()


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


def changed(file, old, new, count=1):
    """A copy of the watched source files with one edit; returns the folder (an "omlx" folder in one of its own)."""
    d = os.path.join(tempfile.mkdtemp(prefix="omlxcheck-"), "omlx")
    for f in FILES:
        os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
        shutil.copy(os.path.join(PKG, f), os.path.join(d, f))
    p = os.path.join(d, file)
    s = open(p).read()
    assert s.count(old) >= 1, (file, old)
    open(p, "w").write(s.replace(old, new, count))
    return d


def kinds(switch, d):
    return sorted({k for k, _ in oc.problems(switch, d)})


check("the installed oMLX passes for the two switches and kvpack",
      oc.problems("storetail") == [] and oc.problems("snapthin") == [] and oc.problems("kvpack") == [], f"(oMLX {oc.version(PKG)})")

# --- changes that must not matter
d = changed("cache/paged_ssd_cache.py", "    def forget_gdn_checkpoint(", "    # a new comment\n\n    def forget_gdn_checkpoint(")
check("a comment and a blank line before a function: still passes", oc.problems("snapthin", d) == [])
d = changed("cache/prefix_cache.py", '"""Commit one staged recurrent checkpoint through its provider."""',
            '"""Commit one staged checkpoint.\n\n        Reworded.\n        """\n        # and a comment')
check("a reworded docstring and a comment inside: still passes", oc.problems("snapthin", d) == [])

# --- changes that must turn a switch off
d = changed("cache/prefix_cache.py", "        if not callable(commit_checkpoint):\n            return False",
            "        if not callable(commit_checkpoint):\n            return True")
check("another statement in a short function: body", kinds("snapthin", d) == ["body"] and oc.problems("storetail", d) == [])
check("  ... the switch stays off", not oc.ok("snapthin", d))
os.environ["INKLING_UNVERIFIED_OMLX"] = "1"
check("  ... and runs with INKLING_UNVERIFIED_OMLX=1", oc.ok("snapthin", d))
os.environ.pop("INKLING_UNVERIFIED_OMLX")

s = open(os.path.join(PKG, "cache/prefix_cache.py")).read()
i = s.index("    def _commit_split_gdn_checkpoint(")
j = s.rindex("            return False", i, s.index("\n    def ", i + 10))               # the one that ends the except block
d = changed("cache/prefix_cache.py", s[i:j + 24], s[i:j] + "        return False")      # the same line, one level out
check("the same statements at another indentation: body", kinds("snapthin", d) == ["body"])

d = changed("cache/prefix_cache.py", "        boundary_snapshots: Any,\n        token_count: int,\n        block_hash: bytes,",
            "        boundary_snapshots: Any,\n        block_hash: bytes,\n        token_count: int,")
check("parameters in another order: params", "params" in kinds("snapthin", d))
os.environ["INKLING_UNVERIFIED_OMLX"] = "1"
check("  ... not overridden by INKLING_UNVERIFIED_OMLX=1", not oc.ok("snapthin", d))
os.environ.pop("INKLING_UNVERIFIED_OMLX")

d = changed("cache/prefix_cache.py", "for idx in range(len(block_table.block_ids) - 1, -1, -1):",
            "# for idx in range(len(block_table.block_ids) - 1, -1, -1):\n                for idx in range(len(block_table.block_ids)):")
check("the walk back to the newest snapshot is gone (the line only in a comment): lines", kinds("snapthin", d) == ["lines"])

d = changed("scheduler.py", "def select_boundary_terminal(", "def select_store_end(")
check("the selection function renamed: missing, storetail only", kinds("storetail", d) == ["missing"], str(kinds("storetail", d)))
check("  ... snapthin does not depend on it", oc.problems("snapthin", d) == [])

d = changed("scheduler.py", "        stop_at_generation_prompt: bool = True,\n        system_tail: bool = False,\n    ) -> (",
            "        stop_at_generation_prompt: bool = True,\n        system_tail: bool = False,\n        extra: int = 0,\n    ) -> (")
check("a new trailing parameter on a function wrapped with *args: still passes", oc.problems("storetail", d) == [] and oc.problems("snapthin", d) == [])

d = changed("patches/inkling2/model.py", "class Inkling2TextModel(", "class Inkling2Text(")
check("the model class renamed: missing, both switches", kinds("storetail", d) == ["missing"] and kinds("snapthin", d) == ["missing"])

# --- kvpack's needs
s = open(os.path.join(PKG, "cache/type_handlers.py")).read()
i = s.index("class KVCacheHandler")
j = s.index("    def concatenate_states(", i) + 30
d = changed("cache/type_handlers.py", s[i:j], s[i:j].replace("def concatenate_states(", "def concatenate_states_v2("))
check("kvpack: a handler method renamed: missing", "missing" in kinds("kvpack", d) and oc.problems("snapthin", d) == [])
d = changed("patches/inkling2/kernels.py", "\n_MPP_HEADER = ", "\n_MPP_HEADER_2 = ")
check("kvpack: a kernel source constant renamed: missing", kinds("kvpack", d) == ["missing"])
s = open(os.path.join(PKG, "patches/inkling2/kernels.py")).read()
i = s.index("\n_DECODE_FOLD_SOURCE = ")
j = s.index("\n", s.index("\n", i + 30) + 1)
d = changed("patches/inkling2/kernels.py", s[i:j], s[i:j] + "\n// one more line in the kernel source")
check("kvpack: a kernel source it edits has another text: body", kinds("kvpack", d) == ["body"], str(oc.problems("kvpack", d))[:120])
d = changed("patches/inkling2/model.py", "def attend(self, q, k, v, rel, sink, kv, state=None)", "def attend(self, q, k, v, sink, rel, kv, state=None)")
check("kvpack: attend's parameters in another order: params", "params" in kinds("kvpack", d))
d = changed("cache/paged_ssd_cache.py", "def _signature_numerics(cache_signature: str)", "def _signature_numerics(cache_signature: str, strict: bool = False)")
check("kvpack: a new parameter on a short function whose body is fingerprinted: body", kinds("kvpack", d) == ["body"])
s = open(os.path.join(PKG, "cache/paged_ssd_cache.py")).read()
i = s.index("    def _hot_cache_get(")
j = s.index(")", i)
d = changed("cache/paged_ssd_cache.py", s[i:j + 1], s[i:j] + ", promote: bool = True)")
check("kvpack: a new trailing parameter on a function it only calls: still passes", oc.problems("kvpack", d) == [], str(oc.problems("kvpack", d))[:160])
os.mkdir(os.path.join(os.path.dirname(d), "mlx_lm-9.9.9.dist-info"))
oc._FILES.clear()
check("kvpack: another mlx_lm beside the package: body (not a verified version)",
      kinds("kvpack", d) == ["body"] and "mlx_lm 9.9.9" in oc.problems("kvpack", d)[0][1] and oc.problems("storetail", d) == [])

# --- a switch whose check fails leaves oMLX as it is
def patched_now():
    return (SCH.select_boundary_terminal, SCH.Scheduler._get_boundary_store_override, SCH.Scheduler._emit_prefill_boundary_snapshot,
            PC.BlockAwarePrefixCache.store_cache, PC.BlockAwarePrefixCache._commit_split_gdn_checkpoint,
            TH.KVCacheHandler.concatenate_states, TH.CacheTypeHandler.serialize_state, SCH._collect_cache_storage_arrays,
            SCH.Scheduler._reserve_prefill_capacity)


stock = patched_now()


def unpatched():
    return stock == patched_now()


real = oc.problems
oc.problems = lambda switch, pkg=None: [("body", "test: another body")]
check("storetail.activate() refuses and patches nothing", storetail.activate() is False and unpatched())
check("snapthin.activate() refuses and patches nothing", snapthin.activate() is False and unpatched())
check("kvpack.activate() refuses and patches nothing", kvpack.activate() is False and unpatched() and "early" not in kvpack._ORIG)
check("  ... and says so once (the answer is kept)", kvpack.activate() is False and len([k for k in oc._ANSWERS if k[0] == "kvpack"]) == 1)
oc.problems = real
oc._ANSWERS.clear()

check("oMLX's selection behaves as storetail assumes", storetail.selects_as_verified(SCH.select_boundary_terminal))


def prefers_tail(snapshot_counts, total_tokens, block_size, *, stop_at, shared_ends, system_tail):     # an oMLX that fixed it itself
    got = stock[0](snapshot_counts, total_tokens, block_size, stop_at=stop_at, shared_ends=shared_ends, system_tail=system_tail)
    tails = [tc for tc in snapshot_counts if tc % block_size and tc not in shared_ends and tc <= total_tokens]
    return (max(tails), True, got[2]) if tails and not system_tail else got


check("a selection that behaves differently is noticed", not storetail.selects_as_verified(prefers_tail))
SCH.select_boundary_terminal = prefers_tail
check("  ... and storetail.activate() refuses", storetail.activate() is False and SCH.select_boundary_terminal is prefers_tail
      and SCH.Scheduler._get_boundary_store_override is stock[1])
SCH.select_boundary_terminal = stock[0]
oc._ANSWERS.clear()

check("on the installed oMLX both switches turn on", storetail.activate() is True and snapthin.activate() is True and not unpatched())
check("  ... and kvpack's start-up patches go in", kvpack.activate() is True and TH.KVCacheHandler.concatenate_states is not stock[5]
      and SCH._collect_cache_storage_arrays is not stock[7])
print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
