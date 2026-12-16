#!/usr/bin/env python3
"""The first generated tokens of a reply and their log probabilities over varied prompts, on a side server (:8011):
is the reply's header certain? 121 prompts: twelve questions, each at four thinking efforts with and without a
system prompt, in a second turn, with a tool declared, and one after a tool result. Temperature 0, 4 tokens.

  python3 research/kvcore/first_tokens.py MODEL
"""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_ctx as lc
model = sys.argv[1]
tool = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
users = ["Name three colors.", "What is 17 times 23?", "Write a haiku about rain.", "Translate 'good morning' to French.",
         "Explain what a mutex is in two sentences.", "hi", "Summarize: The cat sat on the mat. It was warm.", "List the planets.",
         "def f(x): return x*2\nWhat does f(4) return?", "Why is the sky blue?", "Continue: one, two, three,", "What's the weather in Oslo?"]
cases = []
for i, u in enumerate(users):
    for effort in ("none", "low", "high", None):
        for sysmsg in (None, "You are a terse assistant."):
            msgs = ([{"role": "system", "content": sysmsg}] if sysmsg else []) + [{"role": "user", "content": u}]
            cases.append((f"u{i} effort={effort} sys={bool(sysmsg)}", msgs, effort, None))
    cases.append((f"u{i} multi-turn", [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hello! How can I help?"},
                                       {"role": "user", "content": u}], "none", None))
    cases.append((f"u{i} tools", [{"role": "user", "content": u}], "none", tool))
cases.append(("after a tool result", [{"role": "user", "content": "What's the weather in Oslo?"},
              {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]},
              {"role": "tool", "tool_call_id": "c1", "content": "4 C, rain"}], "none", tool))
worst = []
heads = {}
for name, msgs, effort, tools in cases:
    body = {"model": model, "max_tokens": 4, "temperature": 0.0, "logprobs": True, "top_logprobs": 5, "messages": msgs}
    if effort: body["reasoning_effort"] = effort
    if tools: body["tools"] = tools
    req = urllib.request.Request("http://127.0.0.1:8011/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    try:
        r = json.load(urllib.request.urlopen(req))
    except Exception as e:
        print(name, "error", repr(e)[:120]); continue
    lp = ((r["choices"][0].get("logprobs") or {}).get("content")) or []
    toks = [(x.get("token"), round(x.get("logprob", 0), 5), [(t.get("token"), round(t.get("logprob", 0), 3)) for t in (x.get("top_logprobs") or [])[:3]]) for x in lp[:3]]
    if toks:
        worst.append((toks[0][1], name, toks))
        heads[tuple(t[0] for t in toks[:2])] = heads.get(tuple(t[0] for t in toks[:2]), 0) + 1
    else:
        print(name, "no logprobs", json.dumps(r)[:200].replace(lc.cb.KEY, "KEY"))
worst.sort()
print(f"{len(worst)} prompts; first two tokens: {heads}")
print("lowest log probability of the first token:")
for lpv, name, toks in worst[:6]:
    print(f"  {lpv:9.5f}  {name}: {toks}")
print("highest:", worst[-1][0] if worst else None)
