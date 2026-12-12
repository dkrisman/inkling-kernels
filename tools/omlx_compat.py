#!/usr/bin/env python3
"""Would the prompt-cache switches (storetail, snapthin) and the packed cache (kvpack) still patch this oMLX? Reads source only; runs nothing of it.

  tools/omlx_compat.py                      the oMLX production runs (tools/live_env.sh: OMLX_BIN)
  tools/omlx_compat.py DIR [DIR ...]        other omlx package folders (the folder that holds scheduler.py): another
                                            install, or the files of a release that is not installed
  tools/omlx_compat.py --record [DIR]       the KNOWN lines for omlxcheck.py, to add once tests/test_storetail.py,
                                            tests/test_snapthin.py, the six tests/test_kv*.py and the side-server runs pass there

Exit status 1 if a switch would stay off on any of the folders.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import omlxcheck as oc  # noqa: E402


def default_dir():
    exe = os.environ.get("OMLX_BIN") or os.path.expanduser("~/.local/share/omlx-0.8.6rc1/bin/omlx")
    hits = glob.glob(os.path.join(os.path.dirname(os.path.dirname(exe)), "lib", "python*", "site-packages", "omlx"))
    return hits[0] if hits else None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    record = "--record" in sys.argv
    dirs = [os.path.abspath(os.path.expanduser(a)) for a in args] or [default_dir()]
    bad = 0
    for pkg in dirs:
        if not pkg or not os.path.exists(os.path.join(pkg, "scheduler.py")):
            print(f"{pkg}: no scheduler.py here (give the omlx package folder)")
            bad += 1
            continue
        ver = oc.version(pkg)
        if record:
            seen = set()
            for needs in oc.NEEDS.values():
                for need in needs:
                    key = f"{need.file}:{need.name}"
                    if need.body and key not in seen:
                        seen.add(key)
                        info = oc._load(pkg, need.file)
                        node = info["nodes"].get(need.name)
                        if node is not None:
                            print(f'    "{key}": {{"{oc.fingerprint(info, node)}": "{ver}"}},')
            continue
        print(f"oMLX {ver} ({pkg})")
        for switch in oc.NEEDS:
            found = oc.problems(switch, pkg)
            hard = [t for k, t in found if k in ("missing", "params")]
            if not found:
                print(f"  {switch}: the watched functions are as on the verified versions, the switch turns on")
            else:
                bad += 1
                print(f"  {switch}: stays OFF" + ("" if hard else " (INKLING_UNVERIFIED_OMLX=1 would run it for a test)"))
                for kind, text in found:
                    print(f"    [{kind}] {text}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
