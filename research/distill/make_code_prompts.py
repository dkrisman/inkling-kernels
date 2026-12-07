#!/usr/bin/env python3
"""English code-edit prompts over real source files (CARBON's long-trunk corpus, NOTES E51).

Each prompt puts one source file (or two from the same package) of roughly 2k-8k tokens in context
and asks for an edit, tests, a review or an explanation, in English, at reasoning effort "low", so
most generated tokens are code or prose about the code rather than short-context thinking. These
are the requests the long-prompt drafter trunk serves (prompts of 1,024+ tokens).

  python3 make_code_prompts.py OUT.json [--n 1200] [--root SITE_PACKAGES] [--seed 5]

Sources: .py, .h, .cpp, .c files of 7k-28k characters under ROOT (default: the oMLX 0.8.4
environment's site-packages: transformers, pandas, scipy, numpy, mlx, mlx-lm, pygments, rich,
pydantic, ...), at most --per-package from any one package. Used locally as model input only.
"""
import argparse
import json
import os
import random
import re

EXTS = {".py": "python", ".h": "cpp", ".cpp": "cpp", ".c": "c"}

FULL_EDIT = [
    "Add type hints to every function and method that lacks them. Reply with the complete updated file in one code block, nothing else.",
    "Add a module-level logger and log a debug line at the start of `{fn}`, and a warning wherever it handles an error. Reply with the complete updated file in one code block, nothing else.",
    "Rename `{fn}` to `{fn}_impl` and keep a thin deprecated wrapper named `{fn}` that warns with DeprecationWarning. Reply with the complete updated file in one code block, nothing else.",
    "Add input validation to `{fn}`: raise ValueError with a clear message for invalid arguments. Reply with the complete updated file in one code block, nothing else.",
    "Write or improve docstrings for every public function and class in Google style. Reply with the complete updated file in one code block, nothing else.",
    "Replace string formatting with f-strings throughout and remove any unused imports. Reply with the complete updated file in one code block, nothing else.",
    "Add a `timeout` keyword argument (default None) to `{fn}` and thread it through to anything it calls that can block. Reply with the complete updated file in one code block, nothing else.",
    "Make `{fn}` cache its results with functools.lru_cache where that is safe, and explain in a comment where it is not. Reply with the complete updated file in one code block, nothing else.",
]
TARGETED = [
    "Refactor `{fn}` to reduce its nesting and length without changing behavior. Show only the rewritten function and any new helpers.",
    "`{fn}` is reported to be slow on large inputs. Rewrite it to be faster and explain the change in two sentences after the code.",
    "Add support for an optional `dry_run` flag to `{fn}`. Show the updated function and describe how callers should use it.",
    "Show a unified diff that makes `{fn}` handle empty inputs gracefully.",
    "Split `{fn}` into two or three smaller functions with clear names. Show the new code only.",
]
TESTS = [
    "Write pytest unit tests for `{fn}` covering normal use, edge cases and error handling. Reply with one test file.",
    "Write a small property-based test suite with hypothesis for `{fn}`, and explain each property in one line.",
    "Write tests for the public API of this module that would catch a regression in `{fn}`. Use pytest fixtures where they help.",
]
REVIEW = [
    "Review this file as a senior engineer: list concrete bugs, edge cases and risky patterns, each with a suggested fix in code.",
    "Explain how `{fn}` works step by step, then describe one change that would make it easier to test.",
    "Summarize what this module does, its main classes and functions, and how data flows between them. Then point out two places that could be simplified.",
    "Identify any thread-safety or resource-leak problems in this code and show the corrected snippets.",
]
PORT = [
    "Port `{fn}` and anything it depends on in this file to idiomatic TypeScript. Reply with one code block.",
    "Port `{fn}` to Rust with equivalent behavior and error handling. Reply with one code block and a short note on differences.",
    "Port `{fn}` to Go. Reply with one code block.",
]
C_EDIT = [
    "Add Doxygen comments to every declaration in this header. Reply with the complete updated file in one code block.",
    "Review this C/C++ code for undefined behavior, ownership mistakes and missing const. List each issue with a corrected snippet.",
    "Explain what the main types and functions in this file do and how a caller would use them, with a short usage example.",
    "Write a minimal C++ example program that exercises the main API declared here, with comments.",
]
MIX = [(FULL_EDIT, 0.40), (TARGETED, 0.20), (TESTS, 0.15), (REVIEW, 0.15), (PORT, 0.10)]


def functions(src, lang):
    if lang == "python":
        names = re.findall(r"^\s*def ([A-Za-z_][A-Za-z0-9_]{2,})\(", src, flags=re.M)
    else:
        names = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\([^;{)]*\)\s*(?:const\s*)?[{;]", src)
    names = [n for n in names if not n.startswith("__") and n not in ("if", "for", "while", "switch", "return")]
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--root", default=os.path.expanduser("~/.local/share/omlx-0.8.4/lib/python3.12/site-packages"))
    ap.add_argument("--per-package", type=int, default=60)
    ap.add_argument("--heldout", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    by_pkg = {}
    for dp, dn, fn in os.walk(a.root):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            ext = os.path.splitext(f)[1]
            if ext not in EXTS:
                continue
            p = os.path.join(dp, f)
            try:
                n = os.path.getsize(p)
            except OSError:
                continue
            if 7000 <= n <= 28000:
                by_pkg.setdefault(os.path.relpath(dp, a.root).split(os.sep)[0], []).append(p)
    files = []
    for pkg, ps in sorted(by_pkg.items()):
        rng.shuffle(ps)
        files += [(pkg, p) for p in ps[:a.per_package]]
    rng.shuffle(files)
    prompts = []
    for pkg, path in files:
        if len(prompts) >= a.n:
            break
        try:
            src = open(path, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        lang = EXTS[os.path.splitext(path)[1]]
        fns = functions(src, lang)
        if lang == "python":
            group = rng.choices([m[0] for m in MIX], weights=[m[1] for m in MIX])[0]
        else:
            group = C_EDIT
        tmpl = rng.choice(group)
        if "{fn}" in tmpl:
            if not fns:
                continue
            tmpl = tmpl.replace("{fn}", rng.choice(fns))
        name = os.path.relpath(path, a.root)
        text = f"Here is `{name}` from the {pkg} project:\n\n```{lang}\n{src}\n```\n\n{tmpl}"
        i = len(prompts)
        prompts.append({"id": f"ce{i:04d}", "seed": f"code-edit: {name}", "category": "code_edit",
                        "language": "English", "split": "heldout" if rng.random() < a.heldout else "train",
                        "prompt": text, "effort": "low"})
    json.dump(prompts, open(a.out, "w"), indent=0)
    print(f"{len(prompts)} prompts from {len(by_pkg)} packages -> {a.out}; "
          f"{sum(p['split'] == 'heldout' for p in prompts)} held out")


if __name__ == "__main__":
    main()
