#!/usr/bin/env python3
"""List every place this repo monkeypatches oMLX / mlx_lm, and check each target in an oMLX install.

  python3 tools/patch_sites.py scan > sites.json                      (any Python; AST only)
  <omlx-env python> -I tools/patch_sites.py check sites.json > out    (imports the targets)
  python3 tools/patch_sites.py compare out-0.8.3 out-0.8.4            (what changed per site)

A site is an assignment `X.attr = ...` (or `setattr(X, "attr", ...)`) where X resolves, through the
file's imports, to an omlx or mlx_lm module, class or attribute chain. `check` imports the target's
owner, records whether the attribute exists and a hash of its source (functions, methods, classes),
so `compare` can say: same source, changed source, or missing.
"""
import ast
import hashlib
import importlib
import inspect
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIXES = ("omlx", "mlx_lm", "mlx_vlm")


def _files():
    for d in (ROOT, os.path.join(ROOT, "omlx_hook")):
        for n in sorted(os.listdir(d)):
            if n.endswith(".py") and not n.startswith("test_"):
                yield os.path.join(d, n)


def _chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return list(reversed(parts))
    return None


def scan():
    sites = []
    for path in _files():
        try:
            tree = ast.parse(open(path).read())
        except SyntaxError:
            continue
        alias = {}   # local name -> dotted origin
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith(PREFIXES):
                        alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(PREFIXES):
                for a in node.names:
                    alias[a.asname or a.name] = f"{node.module}.{a.name}"
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr"
                  and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)):
                ch = _chain(node.args[0])
                if ch and ch[0] in alias:
                    sites.append({"file": os.path.relpath(path, ROOT), "line": node.lineno,
                                  "target": ".".join([alias[ch[0]]] + ch[1:] + [node.args[1].value])})
                continue
            for t in targets:
                for el in (t.elts if isinstance(t, ast.Tuple) else [t]):
                    ch = _chain(el) if isinstance(el, ast.Attribute) else None
                    if ch and ch[0] in alias and len(ch) >= 2:
                        sites.append({"file": os.path.relpath(path, ROOT), "line": node.lineno,
                                      "target": ".".join([alias[ch[0]]] + ch[1:])})
    json.dump(sites, sys.stdout, indent=1)


def _resolve(dotted):
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except Exception:  # noqa: BLE001
            continue
        for p in parts[i:]:
            obj = getattr(obj, p)
        return obj
    raise ImportError(dotted)


def check(path):
    out = {}
    import omlx
    out["__version__"] = getattr(omlx, "__version__", "?")
    for s in json.load(open(path)):
        t = s["target"]
        if t in out:
            continue
        owner, _, attr = t.rpartition(".")
        rec = {}
        try:
            o = _resolve(owner)
            rec["owner"] = "ok"
            if hasattr(o, attr):
                v = inspect.getattr_static(o, attr) if inspect.isclass(o) else getattr(o, attr)
                v = getattr(v, "__func__", v)
                try:
                    src = inspect.getsource(v)
                    rec["hash"] = hashlib.sha1(src.encode()).hexdigest()[:12]
                    rec["lines"] = src.count("\n")
                except (TypeError, OSError):
                    rec["hash"] = f"value:{type(v).__name__}"
            else:
                rec["attr"] = "missing"
        except Exception as e:  # noqa: BLE001
            rec["owner"] = f"error: {type(e).__name__}: {str(e)[:80]}"
        out[t] = rec
    json.dump(out, sys.stdout, indent=1)


def compare(a, b, sites_path=None):
    A, B = json.load(open(a)), json.load(open(b))
    print(f"{A.get('__version__')} -> {B.get('__version__')}")
    rows = {"same": [], "changed": [], "missing in new": [], "new attribute (ours only)": [], "owner error": []}
    for t in sorted(k for k in A if k != "__version__"):
        x, y = A[t], B.get(t, {})
        if y.get("owner", "") != "ok":
            rows["owner error"].append(f"{t}  ({y.get('owner')})")
        elif x.get("attr") == "missing" and y.get("attr") == "missing":
            rows["new attribute (ours only)"].append(t)
        elif y.get("attr") == "missing":
            rows["missing in new"].append(t)
        elif x.get("hash") == y.get("hash"):
            rows["same"].append(t)
        else:
            rows["changed"].append(f"{t}  ({x.get('lines')} -> {y.get('lines')} lines)")
    for k, v in rows.items():
        print(f"\n## {k}: {len(v)}")
        for t in v:
            print("  " + t)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "scan":
        scan()
    elif cmd == "check":
        check(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])
