import difflib, importlib, inspect, os, sys, json, subprocess
targets = sys.argv[1:]
def src(py, t):
    code = ("import importlib,inspect,sys\nt=sys.argv[1]\nparts=t.split('.')\n"
            "for i in range(len(parts),0,-1):\n  try:\n    o=importlib.import_module('.'.join(parts[:i])); break\n  except Exception: pass\n"
            "for p in parts[i:]: o=inspect.getattr_static(o,p) if inspect.isclass(o) else getattr(o,p)\n"
            "o=getattr(o,'__func__',o)\nprint(inspect.getsource(o))")
    return subprocess.run([py, "-I", "-c", code, t], capture_output=True, text=True).stdout.splitlines()
P3 = os.path.expanduser("~/.local/share/omlx-0.8.4/bin/python"); P4 = os.path.expanduser("~/src/inkling-research/omlx-085-env/bin/python")
for t in targets:
    a, b = src(P3, t), src(P4, t)
    print(f"\n######## {t}")
    print("\n".join(difflib.unified_diff(a, b, "0.8.4", "0.8.5", lineterm="", n=1)))
