"""M6 demo: replay one BFCL task from two saved runs side by side. No GPU and no model: it only reads results.

    cd code
    python3 m6_demo_replay.py ../results/run10/m6/multi_turn_long_context__streaming_llm__b5120__n200 \
                              ../results/run10/m6/multi_turn_long_context__turn_aware__b5120__n200 --step
    python3 m6_demo_replay.py ../results/run10/m6/multi_turn_long_context__streaming_llm__b2560__n200 \
                              ../results/run10/m6/multi_turn_long_context__turn_aware__b2560__n200 \
                              --task multi_turn_long_context_142 --step

Per turn: the user's request (the same on both sides), what each run did (tool calls, the size of each tool result,
the reply) and BFCL's verdict for that turn. --step waits for Enter between turns, for a screen recording with a
voice-over. Default task 145 at the 8x cap: in turn 1 the user asks to add "this one" (Zeta Corp, named in turn 0)
to the watchlist; StreamingLLM, which deletes the oldest history first, adds ZOOM; M5 keeps the user's requests and
adds ZETA. Plain Python 3.9+, standard library plus m6_turns.py (next to this file).
"""
import argparse
import glob
import itertools
import json
import os
import sys
import textwrap

from m6_turns import first_fail

PRESS = {"none": "Full cache", "snapkv": "SnapKV", "streaming_llm": "StreamingLLM",
         "turn_aware": "M5 (turn-aware, ours)"}
RULE = {"none": "keeps everything", "snapkv": "keeps the tokens the current question attends to",
        "streaming_llm": "deletes the oldest history first",
        "turn_aware": "deletes old tool outputs first, keeps the user's requests"}

ap = argparse.ArgumentParser()
ap.add_argument("left", help="BFCL run folder shown on the left")
ap.add_argument("right", help="BFCL run folder shown on the right")
ap.add_argument("--task", default="multi_turn_long_context_145")
ap.add_argument("--step", action="store_true", help="wait for Enter between turns")
ap.add_argument("--width", type=int, default=160, help="terminal width in characters")
ap.add_argument("--no-color", action="store_true")
a = ap.parse_args()
color = (lambda code, s: s) if a.no_color or not sys.stdout.isatty() else (lambda code, s: f"\033[{code}m{s}\033[0m")
W = (a.width - 3) // 2


def entry(run, kind):
    """The task's line in the run's result or score file (the score file lists failed tasks only)."""
    files = glob.glob(os.path.join(run, kind, "*", "multi_turn", f"*_{kind}.json"))
    for line in open(files[0]) if files else []:
        e = json.loads(line)
        if e.get("id") == a.task:
            return e
    return None


def load(run):
    parts = os.path.basename(os.path.normpath(run)).split("__")
    press, mode = parts[1], parts[2]
    cap = f"{40960 // int(mode[1:])}x cap ({int(mode[1:]):,} tokens per conversation)" if mode.startswith("b") \
        else "no cap"
    res, score = entry(run, "result"), entry(run, "score")
    if res is None:
        sys.exit(f"{a.task} not found in {run}")
    fail, msg = None, ""
    if score:
        fail = first_fail(score.get("error", {}))[0]
        m = score["error"].get("error_message", "")
        msg = " ".join(m) if isinstance(m, list) else str(m)
    # inference_log alternates app-state lists ([{"role": "state_info"}, ...]) and one dict per turn
    # ({"begin_of_turn_query": [...], "step_0": [...], ...}); only the turn dicts are shown
    turns = []
    for item in res.get("inference_log", []):
        for d in item if isinstance(item, list) else [item]:
            if isinstance(d, dict) and "begin_of_turn_query" in d:
                steps = sorted((k for k in d if k.startswith("step_")), key=lambda k: int(k[5:]))
                turns.append((d["begin_of_turn_query"], [m for k in steps for m in d[k]]))
    return {"name": PRESS.get(press, press), "rule": RULE.get(press, ""), "cap": cap, "fail": fail, "msg": msg,
            "turns": turns}


def describe(msgs):
    """One line per action: tool calls as BFCL decoded them, tool result sizes, the text reply."""
    out = []
    for m in msgs:
        role, content = m.get("role"), str(m.get("content") or "")
        if role == "handler_log" and m.get("model_response_decoded"):
            out.append("calls " + ", ".join(str(c) for c in m["model_response_decoded"]))
        elif role == "tool":
            out.append(f"tool returns {len(content):,} characters")
        elif role == "assistant" and content and "<tool_call>" not in content:
            out.append("says: " + " ".join(content.split())[:280])
    return out or ["(no action)"]


def column(lines):
    return [w for line in lines for w in (textwrap.wrap(line, W, subsequent_indent="   ") or [""])]


def verdict(run, t):
    if run["fail"] is None or t < run["fail"]:
        return "32", "correct"
    if t == run["fail"]:
        return "31", "WRONG: " + run["msg"]
    return "2", "(task already failed)"


L, R = load(a.left), load(a.right)
print(color("1", f"Task {a.task}: same model (Qwen3-8B), same memory cap; only the deletion rule differs"))
for side, run in (("LEFT ", L), ("RIGHT", R)):
    print(f"{side}  {run['name']}, {run['cap']}: {run['rule']}")
print()
n = max(len(L["turns"]), len(R["turns"]))
for t in range(n):
    query = L["turns"][t][0] if t < len(L["turns"]) else R["turns"][t][0]
    print("-" * a.width)
    print(color("1", f"Turn {t}, user: ") + " ".join(str(m.get("content", "")) for m in query))
    print(color("2", L["name"].ljust(W)) + " | " + color("2", R["name"]))
    left = describe(L["turns"][t][1]) if t < len(L["turns"]) else []
    right = describe(R["turns"][t][1]) if t < len(R["turns"]) else []
    for x, y in itertools.zip_longest(column(left), column(right), fillvalue=""):
        print(x.ljust(W) + " | " + y)
    (cl, vl), (cr, vr) = verdict(L, t), verdict(R, t)
    for x, y in itertools.zip_longest(textwrap.wrap(vl, W), textwrap.wrap(vr, W), fillvalue=""):
        print(color(cl, x.ljust(W)) + " | " + color(cr, y))
    if a.step and t < n - 1:
        input(color("2", "[Enter] next turn"))
print("-" * a.width)
for run in (L, R):
    result = "all turns correct" if run["fail"] is None else f"failed at turn {run['fail']}"
    print(color("1", f"{run['name']}: {result}"))
