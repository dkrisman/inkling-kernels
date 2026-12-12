#!/usr/bin/env python3
"""One model alone on a side server.

In the data folder BASE (a copy of oMLX's settings.json and model_settings.json, never oMLX's own folder), MODEL
becomes the only default with nothing pinned, and the model folder becomes BASE/no-models (empty), so the server
sees the Hugging Face cache only and loads MODEL alone. Prints the empty folder, for side.sh's OMLX_MODEL_DIR.

  export OMLX_MODEL_DIR=$(tools/side_only.py BASE MODEL)
"""
import json
import os
import sys

base, model = os.path.abspath(sys.argv[1]), sys.argv[2]
assert base != os.path.abspath(os.path.expanduser("~/.omlx")), "never the server's own data folder"
empty = os.path.join(base, "no-models")
os.makedirs(empty, exist_ok=True)
p = os.path.join(base, "model_settings.json")
s = json.load(open(p))
assert model in s["models"], f"{model} has no entry in model_settings.json"
for name, m in s["models"].items():
    m["is_default"], m["is_pinned"] = name == model, False
json.dump(s, open(p, "w"), indent=2)
p = os.path.join(base, "settings.json")
s = json.load(open(p))
s["model"]["model_dirs"], s["model"]["model_dir"] = [empty], empty
json.dump(s, open(p, "w"), indent=2)
print(empty)
