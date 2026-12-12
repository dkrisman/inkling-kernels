"""Is this oMLX still the one a prompt-cache switch was verified on? (storetail.py, snapthin.py, kvpack.py)

The switches wrap oMLX internals by name. A release that renames one is caught at activation anyway (an
AttributeError: the switch stays off). This check catches the quieter cases, before anything is patched:

  - a wrapped function takes other parameters: the wrapper would raise inside a store, and oMLX would go on
    without storing the prompt;
  - a short function whose behaviour a switch relies on has another body than on the versions it was verified on;
  - a long function no longer has the lines a switch relies on (the call it intercepts, the loop that walks back
    to the newest block that has a snapshot);
  - the model classes the switches recognize Inkling by are gone (the switches would do nothing, silently).

A switch that fails stays off and says why in the log; oMLX then runs as it does without it, also on a cache folder
the switch wrote (without kvpack the server drops packed blocks and those prompts prefill once).
kvpack also asks for the mlx_lm version it was verified on (it patches mlx_lm's batch cache and adopts its KVCache). INKLING_UNVERIFIED_OMLX=1 lets a switch run on changed bodies and lines (for a
side server that tests a new oMLX); missing names and other parameters are never overridden.

The check reads oMLX's source files, not the live functions: other modules of this repo wrap some of them too.
`tools/omlx_compat.py [omlx package folder ...]` prints it for any oMLX source tree, installed or not, and the
fingerprints to add to KNOWN once the switches' tests and side-server runs pass on a new version.
"""
from __future__ import annotations

import ast
import hashlib
import io
import logging
import os
import re
import tokenize
from typing import NamedTuple

log = logging.getLogger("inkling_kernels")


class Need(NamedTuple):
    file: str                       # under the omlx package folder
    name: str                       # function, Class.method, Class, or a module-level name (assigned or imported)
    params: tuple = ()              # the leading parameters, in order (what a wrapper passes by position)
    keywords: tuple = ()            # parameters that must exist anywhere (what a wrapper passes or reads by name)
    body: bool = False              # the body must be one of KNOWN's
    lines: tuple = ()               # source lines the function must contain (whitespace collapsed)
    why: str = ""


_STORE = "cache/prefix_cache.py"
_SSD = "cache/paged_ssd_cache.py"
NEEDS = {
    "storetail": (
        Need("scheduler.py", "select_boundary_terminal", ("snapshot_counts", "total_tokens", "block_size"),
             ("stop_at", "shared_ends", "system_tail"), why="replaced; its behaviour is tested at activation"),
        Need("scheduler.py", "Scheduler._get_boundary_store_override", ("self",), lines=("terminal = select_boundary_terminal(",),
             why="wrapped; must pick the store's end through the module's selection function"),
        Need("patches/inkling2/model.py", "Model", why="how an Inkling request is recognized"),
        Need("patches/inkling2/model.py", "Inkling2TextModel", why="how an Inkling request is recognized"),
    ),
    "snapthin": (
        Need("scheduler.py", "Scheduler._emit_prefill_boundary_snapshot", ("self", "request", "prompt_cache", "total_tokens"), body=True,
             why="wrapped; skipped for a boundary that keeps no snapshot"),
        Need("scheduler.py", "Scheduler._emit_prefill_tail_snapshot", ("self",), why="wrapped"),
        Need("scheduler.py", "Scheduler._get_boundary_store_override", ("self",), why="wrapped"),
        Need(_STORE, "BlockAwarePrefixCache._commit_split_gdn_checkpoint",
             ("self", "boundary_snapshots", "token_count", "block_hash", "layer_cache_types", "layer_meta_states"), body=True,
             why="wrapped; answers for the snapshots that are left out"),
        Need(_STORE, "BlockAwarePrefixCache._has_split_gdn_checkpoint", ("self", "block_hash", "layer_cache_types"), body=True,
             why="decides whether a stored block still needs its snapshot"),
        Need(_STORE, "BlockAwarePrefixCache._gdn_split_layout_supported", ("self", "layer_cache_types"), why="called"),
        Need(_STORE, "BlockAwarePrefixCache.store_cache", ("self", "request_id", "tokens", "cache_data"), ("_store_exact_terminal",),
             lines=("self._commit_split_gdn_checkpoint(", "if not checkpoint_committed:"),
             why="wrapped; must commit snapshots through the method and stop a store only on its answer"),
        Need(_STORE, "BlockAwarePrefixCache.reconstruct_cache",
             lines=("for idx in range(len(block_table.block_ids) - 1, -1, -1):", "self.paged_cache.allocated_blocks.get(",
                    "get_gdn_checkpoint_file"),
             why="a restore must walk back to the newest block that has a snapshot"),
        Need(_SSD, "PagedSSDCacheManager.has_gdn_checkpoint", ("self", "source_block_hash", "cache_signature"), body=True, why="called"),
        Need(_SSD, "PagedSSDCacheManager.forget_gdn_checkpoint", ("self", "source_block_hash", "cache_signature"), body=True,
             why="called to remove a snapshot the rule no longer keeps"),
        Need(_SSD, "PagedSSDCacheManager.gdn_cache_signature_for", ("self",), ("model_name", "num_layers", "block_size", "layer_cache_types"),
             why="called"),
        Need("patches/inkling2/model.py", "Model", why="how an Inkling request is recognized"),
        Need("patches/inkling2/model.py", "Inkling2TextModel", why="how an Inkling request is recognized"),
    ),
}

_TH = "cache/type_handlers.py"
_KN = "patches/inkling2/kernels.py"
_NA = "utils/nax_attention.py"
NEEDS["kvpack"] = (
    # the model
    Need("patches/inkling2/model.py", "Inkling2Attention.attend", ("self", "q", "k", "v", "rel", "sink", "kv", "state"), body=True,
         why="wrapped; the packed path stands in for what it does with a full-attention cache"),
    Need("patches/inkling2/model.py", "Model", why="how an Inkling request is recognized"),
    Need("patches/inkling2/model.py", "Inkling2TextModel", why="how an Inkling request is recognized"),
    # oMLX's attention kernels, which the packed kernels are built from
    Need(_KN, "_MPP_HEADER", body=True, why="the packed decode kernel's header"),
    Need(_KN, "_DECODE_FOLD_SOURCE", body=True, why="edited into the fold over records and tail"),
    Need(_KN, "_flash_decode", ("parts", "kv_inputs", "kv_template", "q"), body=True, why="the tail kernel is this without its fold"),
    Need(_KN, "_bf16_part", ("variant",), body=True, why="called for the tail"),
    Need(_KN, "_use_flash_decode", ("q", "k"), why="called"),
    Need(_KN, "gqa_flash_decode_attention", ("q", "k", "v", "rel", "sink"), ("scale", "window"), why="called"),
    Need(_KN, "banded_sink_attention", ("q", "k", "v", "rel", "sink"), ("scale", "window"), why="called"),
    Need(_KN, "is_nax_available", why="called"),
    Need(_KN, "_DECODE_CHUNK", why="read"), Need(_KN, "_DECODE_STAGERS", why="read"),
    Need(_KN, "_VERIFY_GROUPS_PER_TG", why="read"), Need(_KN, "_VERIFY_MAX_ROW_GROUPS", why="read"),
    Need(_NA, "_kernel", body=True, why="the prefill kernel, run over segments"),
    Need(_NA, "_run_banded", body=True, why="the prefill kernel, run over segments"),
    Need(_NA, "_pass_edges", body=True, why="the prefill passes"),
    Need(_NA, "banded_check_passed", why="called"),
    Need(_NA, "_BANDED_EVAL_PASSES", why="read"), Need(_NA, "_BANDED_PASS_KEYS", why="read"), Need(_NA, "_BK", why="read"),
    Need(_NA, "_METAL_TYPES", why="read"), Need(_NA, "_THREADS", why="read"), Need(_NA, "_WM", why="read"),
    # the scheduler
    Need("scheduler.py", "Scheduler._reserve_prefill_capacity", ("self", "cache_list", "tokens", "request_id"), why="wrapped"),
    Need("scheduler.py", "_collect_cache_storage_arrays", ("cache_obj",), body=True, why="replaced for a packed cache"),
    Need("scheduler.py", "Scheduler._prepare_prefix_cache_for_request", ("self", "request"), why="wrapped"),
    # the prompt cache
    Need(_TH, "CacheTypeHandler.serialize_state", ("self", "cache_obj"), body=True, why="replaced for a packed cache"),
    Need(_TH, "KVCacheHandler.concatenate_states", ("self", "states"), body=True, why="replaced for blocks of records"),
    Need(_TH, "KVCacheHandler.reconstruct_cache", ("self", "state", "meta_state"), body=True, why="replaced for blocks of records"),
    Need(_STORE, "BlockAwarePrefixCache.store_cache", ("self", "request_id", "tokens", "cache_data"),
         lines=("self.paged_cache.find_cached_block(",), why="wrapped; an exact block replaces a packed one through the block lookup"),
    Need(_STORE, "BlockAwarePrefixCache.fetch_cache", ("self", "request_id", "tokens"),
         lines=("self.paged_cache.find_shared_prefix(", "self._find_best_prefix_match("),
         why="wrapped; a short request's match must go through these two lookups"),
    Need(_STORE, "BlockAwarePrefixCache._find_best_prefix_match", ("self", "tokens"), body=True, why="wrapped; its result is cut at a packed block"),
    Need(_STORE, "BlockAwarePrefixCache._forget_incompatible_ssd_block", ("self", "block_hash", "block_id"), why="called"),
    Need(_SSD, "_cache_compat_signature", (), ("numerics",), body=True, why="wrapped; packed blocks are marked in the numerics field"),
    Need(_SSD, "_signature_numerics", ("cache_signature",), body=True, why="called to read that mark"),
    Need(_SSD, "PagedSSDCacheManager.save_block", ("self", "block_hash", "cache_data"),
         lines=("_cache_compat_signature(",), why="wrapped; must build the block's signature through the module function"),
    Need(_SSD, "PagedSSDCacheManager._signature_numerics_match", ("self", "cache_signature"), body=True, why="wrapped"),
    Need(_SSD, "PagedSSDCacheManager._pending_write_buffer_get", ("self", "block_hash"), why="called"),
    Need(_SSD, "PagedSSDCacheManager._hot_cache_get", ("self", "block_hash"), why="called"),
    Need("cache/paged_cache.py", "PagedCacheManager.find_shared_prefix", ("self", "tokens"), body=True, why="wrapped; its result is cut at a packed block"),
    Need("cache/paged_cache.py", "PagedCacheManager.find_cached_block", ("self", "tokens", "parent_hash"), ("extra_keys",), why="wrapped"),
    Need("models/vlm.py", "VLMModelAdapter.restore_cache", ("self", "caches"), body=True, why="wrapped; a None entry must pass through"),
)

# Versions of other packages a switch was verified with: read from the dist-info folder beside the omlx package
# (not checked where there is none, e.g. a bare source tree).
DEPS = {"kvpack": {"mlx_lm": {"0.32.3.dev8+g0d4d3d04f"}}}

# Bodies the switches were verified on: "file:name" -> {fingerprint: oMLX version it was first seen in}.
# tools/omlx_compat.py --record prints these lines for an oMLX tree.
KNOWN: dict[str, dict[str, str]] = {
    "scheduler.py:Scheduler._emit_prefill_boundary_snapshot": {"c5aba28a2b8e": "0.8.5"},
    "cache/prefix_cache.py:BlockAwarePrefixCache._commit_split_gdn_checkpoint": {"7a23f2874648": "0.8.5"},
    "cache/prefix_cache.py:BlockAwarePrefixCache._has_split_gdn_checkpoint": {"4ded96c86f9c": "0.8.5"},
    "cache/paged_ssd_cache.py:PagedSSDCacheManager.has_gdn_checkpoint": {"d47092dd06ab": "0.8.5"},
    "cache/paged_ssd_cache.py:PagedSSDCacheManager.forget_gdn_checkpoint": {"4b7e2ed920d4": "0.8.5"},
    "patches/inkling2/model.py:Inkling2Attention.attend": {"737b04bf4f75": "0.8.5"},
    "patches/inkling2/kernels.py:_MPP_HEADER": {"57aacadb8a4c": "0.8.5"},
    "patches/inkling2/kernels.py:_DECODE_FOLD_SOURCE": {"1f497fc63abe": "0.8.5"},
    "patches/inkling2/kernels.py:_flash_decode": {"ae32281c1c77": "0.8.5"},
    "patches/inkling2/kernels.py:_bf16_part": {"4760c84f1e62": "0.8.5"},
    "utils/nax_attention.py:_kernel": {"dd6c68fcafc5": "0.8.5"},
    "utils/nax_attention.py:_run_banded": {"8e0f59b5ccf2": "0.8.5"},
    "utils/nax_attention.py:_pass_edges": {"702e5584ad10": "0.8.5"},
    "scheduler.py:_collect_cache_storage_arrays": {"0f4a34e06e53": "0.8.5"},
    "cache/type_handlers.py:CacheTypeHandler.serialize_state": {"f86fa24e8c41": "0.8.5"},
    "cache/type_handlers.py:KVCacheHandler.concatenate_states": {"4f983807cd57": "0.8.5"},
    "cache/type_handlers.py:KVCacheHandler.reconstruct_cache": {"6014d2e50507": "0.8.5"},
    "cache/prefix_cache.py:BlockAwarePrefixCache._find_best_prefix_match": {"976e48963dd2": "0.8.5"},
    "cache/paged_ssd_cache.py:_cache_compat_signature": {"40693b8e72b7": "0.8.5"},
    "cache/paged_ssd_cache.py:_signature_numerics": {"95b1907ac001": "0.8.5"},
    "cache/paged_ssd_cache.py:PagedSSDCacheManager._signature_numerics_match": {"eccb4145d21c": "0.8.5"},
    "cache/paged_cache.py:PagedCacheManager.find_shared_prefix": {"e84be32c0201": "0.8.5"},
    "models/vlm.py:VLMModelAdapter.restore_cache": {"d2efad8116b1": "0.8.5"},
}

_FILES: dict[tuple, dict] = {}


def package_dir() -> str:
    import omlx

    return os.path.dirname(os.path.abspath(omlx.__file__))


def version(pkg: str) -> str:
    try:
        m = re.search(r"""__version__\s*=\s*["']([^"']+)""", open(os.path.join(pkg, "_version.py")).read())
        return m.group(1) if m else "?"
    except OSError:
        return "?"


def _load(pkg: str, file: str) -> dict:
    """name -> (node, source lines, {row: column where a comment starts}) for one source file."""
    key = (pkg, file)
    if key not in _FILES:
        src = open(os.path.join(pkg, file), encoding="utf-8").read()
        tree, rows = ast.parse(src), src.splitlines()
        comments = {t.start[0]: t.start[1] for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.COMMENT}
        found = {}
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if isinstance(target, ast.Name):
                        found.setdefault(target.id, node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    found.setdefault((alias.asname or alias.name).split(".")[0], node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found[node.name] = node
            elif isinstance(node, ast.ClassDef):
                found[node.name] = node
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        found[f"{node.name}.{sub.name}"] = sub
        _FILES[key] = {"nodes": found, "rows": rows, "comments": comments}
    return _FILES[key]


def _code_rows(info: dict, node) -> list:
    """(indent, text) of the function's code lines: no docstring, no comments, no blank lines."""
    skip = set()
    first = node.body[0] if getattr(node, "body", None) else None
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) and isinstance(first.value.value, str):
        skip = set(range(first.lineno, first.end_lineno + 1))
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", ())])
    out = []
    for row in range(start, node.end_lineno + 1):
        if row in skip:
            continue
        text = info["rows"][row - 1]
        if row in info["comments"]:
            text = text[:info["comments"][row]]
        if text.strip():
            out.append((len(text) - len(text.lstrip()), " ".join(text.split())))
    return out


def fingerprint(info: dict, node) -> str:
    rows = _code_rows(info, node)
    base = min(i for i, _ in rows)
    return hashlib.sha1("\n".join(f"{i - base}:{t}" for i, t in rows).encode()).hexdigest()[:12]


def _params(node) -> tuple:
    a = node.args
    return tuple(x.arg for x in a.posonlyargs + a.args), tuple(x.arg for x in a.posonlyargs + a.args + a.kwonlyargs)


def problems(switch: str, pkg: str | None = None) -> list:
    """[(kind, text)] for one switch; kind is "missing" or "params" (never overridden), "body" or "lines"."""
    pkg = pkg or package_dir()
    out, unread = [], set()
    for need in NEEDS[switch]:
        where = f"{need.file}: {need.name}"
        if need.file in unread:
            continue
        try:
            info = _load(pkg, need.file)
        except (OSError, SyntaxError, tokenize.TokenError) as exc:
            unread.add(need.file)
            out.append(("missing", f"{need.file} cannot be read ({exc.__class__.__name__})"))
            continue
        node = info["nodes"].get(need.name)
        if node is None:
            out.append(("missing", f"{where} is gone ({need.why})"))
            continue
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if need.body and isinstance(node, (ast.Assign, ast.AnnAssign)):
                fp = fingerprint(info, node)
                if fp not in KNOWN.get(f"{need.file}:{need.name}", {}):
                    out.append(("body", f"{where} has another value ({fp}) than on the verified versions ({need.why})"))
            continue
        positional, every = _params(node)
        if positional[:len(need.params)] != tuple(need.params) or any(k not in every for k in need.keywords):
            out.append(("params", f"{where} takes ({', '.join(every)}), not ({', '.join(need.params + need.keywords)}, ...)"))
            continue
        if need.body:
            fp = fingerprint(info, node)
            if fp not in KNOWN.get(f"{need.file}:{need.name}", {}):
                out.append(("body", f"{where} has another body ({fp}) than on the verified versions ({need.why})"))
        if need.lines:
            text = "\n".join(t for _, t in _code_rows(info, node))
            for line in need.lines:
                if " ".join(line.split()) not in text:
                    out.append(("lines", f"{where} no longer contains `{line}` ({need.why})"))
    for dist, known in DEPS.get(switch, {}).items():
        import glob

        hits = glob.glob(os.path.join(os.path.dirname(pkg), f"{dist}-*.dist-info"))
        if hits:
            have = os.path.basename(hits[0])[len(dist) + 1:-len(".dist-info")]
            if have not in known:
                out.append(("body", f"{dist} {have} is not a version it was verified with ({', '.join(sorted(known))})"))
    return out


_ANSWERS: dict[tuple, bool] = {}


def ok(switch: str, pkg: str | None = None) -> bool:
    """Whether the switch may patch this oMLX; logs why not (once per answer)."""
    key = (switch, pkg, bool(os.environ.get("INKLING_UNVERIFIED_OMLX")))
    if key not in _ANSWERS:
        _ANSWERS[key] = _ok(switch, pkg)
    return _ANSWERS[key]


def _ok(switch: str, pkg: str | None) -> bool:
    try:
        pkg = pkg or package_dir()
        found = problems(switch, pkg)
    except Exception as exc:  # noqa: BLE001
        log.warning("inkling-kernels: %s OFF: the check of oMLX's source failed (%r)", switch, exc)
        return False
    if not found:
        return True
    hard = [t for k, t in found if k in ("missing", "params")]
    forced = bool(os.environ.get("INKLING_UNVERIFIED_OMLX")) and not hard
    log.warning("inkling-kernels: %s %s: oMLX %s differs from the versions it was verified on: %s%s", switch,
                "runs UNVERIFIED (INKLING_UNVERIFIED_OMLX)" if forced else "OFF", version(pkg), "; ".join(t for _, t in found),
                "" if forced else ". oMLX runs as it does without the switch. To verify: tools/omlx_compat.py")
    return forced
