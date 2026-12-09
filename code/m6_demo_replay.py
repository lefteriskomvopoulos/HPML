"""M6 demo: replay one BFCL task from two saved runs side by side. No GPU and no model: it only reads results.

    cd code
    python3 m6_demo_replay.py ../results/run11/m6/multi_turn_long_context__streaming_llm__b1706__n200 \
                              ../results/run11/m6/multi_turn_long_context__turn_aware__b1706__n200 \
                              --task multi_turn_long_context_142 --turns 2,3 --step --pace 0.3
    python3 m6_demo_replay.py ../results/run10/m6/multi_turn_long_context__streaming_llm__b5120__n200 \
                              ../results/run10/m6/multi_turn_long_context__turn_aware__b5120__n200 --step --pace 0.3

Per turn: the user's request (the same on both sides), what each run did (tool calls, the size of each tool result,
the reply) and BFCL's verdict for that turn. For tasks M5 won (142 at 16x and 24x, 145 at 8x) it also prints short
notes after the key turns (on-screen subtitles for a recording) and colours the key words: the right stock green,
wrong guesses red, the user's reference ("this one", "that stock") yellow. Notes are keyed by task, or by
task@cap when a cap needs its own (142 at 24x). The notes' memory pictures follow from each method's rule (what it
deletes first); our logs do not record the deleted tokens themselves.

Options: --step waits for Enter after the header and between turns (talk over it while recording); --pace S prints one line every S
seconds; --turns 0,1 shows only those turns (the summary still covers all); --width defaults to the terminal's.
Plain Python 3.9+, standard library plus m6_turns.py (next to this file).
"""
import argparse
import glob
import itertools
import json
import os
import re
import shutil
import sys
import textwrap
import time

from m6_turns import first_fail

PRESS = {"none": "Full cache", "snapkv": "SnapKV", "streaming_llm": "StreamingLLM",
         "turn_aware": "M5 (turn-aware, ours)"}
RULE = {"none": "keeps everything", "snapkv": "keeps the tokens the current question attends to",
        "streaming_llm": "deletes the oldest history first",
        "turn_aware": "deletes old tool outputs first, keeps the user's requests"}
# ANSI colour code -> words: 32 green = the right answer, 31 red = a wrong guess, 33 yellow = the user's reference
HIGHLIGHT = {
    "multi_turn_long_context_145": {"32": ["ZETA", "Zeta Corp", "12446"], "31": ["ZOOM", "12345"],
                                    "33": ["this one", "latest order"]},
    "multi_turn_long_context_142": {"32": ["ZETA", "Zeta Corp"], "31": ["ZM", "stock symbol"], "33": ["that stock"]},
}
# Notes printed after a turn (task, or task@cap for one cap only -> turn -> lines)
NOTES = {
    "multi_turn_long_context_145": {
        0: ["The tool returned a long price history, longer than this conversation's whole memory cap.",
            "StreamingLLM keeps only the newest tokens, the end of that price history: the question naming "
            "Zeta Corp is deleted, and its reply already talks about ZOOM.",
            "M5 deletes from the tool output instead and keeps the user's question.",
            "   StreamingLLM keeps:  [tool list] .................................... [end of the price history]",
            "   M5 keeps:            [tool list] [question: Zeta Corp] [part of the price history] [newest tokens]",
            "BFCL grades actions, not wording: both called the right tool, so turn 0 counts as correct for both."],
        1: ["\"This one\" means Zeta Corp from turn 0. StreamingLLM no longer has that question and adds ZOOM.",
            "M5 still has it and adds ZETA. BFCL's checker fails StreamingLLM here, and one wrong turn fails the "
            "whole task."],
        2: ["StreamingLLM opens order 12345 without checking which order is the latest. M5 first looks up the order "
            "history, then opens order 12446, and BFCL marks it correct.",
            "BFCL stopped grading StreamingLLM at turn 1, so this turn is not scored for it."]},
    "multi_turn_long_context_142": {
        3: ["\"That stock\" was named earlier in the conversation. StreamingLLM deleted the oldest history, guesses "
            "ZM and never places the order.",
            "M5 kept the user's earlier requests and places the order for ZETA."]},
    "multi_turn_long_context_142@b1706": {
        2: ["The user names ZETA. The stock tool then returns a price history of about 32,000 characters, many "
            "times this conversation's whole memory cap (1,706 tokens).",
            "StreamingLLM keeps only the newest tokens, the end of that price history: the request naming ZETA is "
            "deleted.",
            "M5 deletes from the old tool output instead and keeps the user's requests.",
            "   StreamingLLM keeps:  [tool list] ......................................... [end of the price history]",
            "   M5 keeps:            [tool list] [requests: Zeta Corp, ZETA] [part of the price history] [newest tokens]"],
        3: ["\"That stock\" means ZETA from the previous turn. StreamingLLM no longer has it, asks for the symbol and "
            "places no order, so BFCL fails the task.",
            "M5 still has the request and buys ZETA. At this cap M5 wins 11 tasks like this one and loses none."]},
}

ap = argparse.ArgumentParser()
ap.add_argument("left", help="BFCL run folder shown on the left")
ap.add_argument("right", help="BFCL run folder shown on the right")
ap.add_argument("--task", default="multi_turn_long_context_145")
ap.add_argument("--step", action="store_true", help="wait for Enter between turns")
ap.add_argument("--pace", type=float, default=0.0, help="seconds between printed lines (0 = all at once)")
ap.add_argument("--turns", default=None, help="turns to show, e.g. 0,1 (default: all)")
ap.add_argument("--width", type=int, default=shutil.get_terminal_size((160, 40)).columns)
ap.add_argument("--no-color", action="store_true")
a = ap.parse_args()
COLOR = not a.no_color and sys.stdout.isatty()
W = (a.width - 3) // 2
SHOW = None if a.turns is None else {int(t) for t in a.turns.split(",")}
MARKS = HIGHLIGHT.get(a.task, {})


def color(code, s):
    return f"\033[{code}m{s}\033[0m" if COLOR else s


def hl(s):
    """Colour the task's key words (after padding, so the columns stay aligned)."""
    if not COLOR:
        return s
    for code, words in MARKS.items():
        for w in words:
            s = re.sub(rf"\b{re.escape(w)}\b", lambda m: f"\033[1;{code}m{m.group(0)}\033[0m", s)
    return s


def out(line=""):
    print(line, flush=True)
    if a.pace:
        time.sleep(a.pace)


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
    return {"name": PRESS.get(press, press), "rule": RULE.get(press, ""), "cap": cap, "mode": mode, "fail": fail,
            "msg": msg, "turns": turns}


def describe(msgs):
    """One line per action: tool calls as BFCL decoded them, tool result sizes, the text reply."""
    lines = []
    for m in msgs:
        role, content = m.get("role"), str(m.get("content") or "")
        if role == "handler_log" and m.get("model_response_decoded"):
            lines.append("calls " + ", ".join(str(c) for c in m["model_response_decoded"]))
        elif role == "tool":
            lines.append(f"tool returns {len(content):,} characters")
        elif role == "assistant" and content and "<tool_call>" not in content:
            lines.append("says: " + " ".join(content.split())[:280])
    return lines or ["(no action)"]


def column(lines):
    return [w for line in lines for w in (textwrap.wrap(line, W, subsequent_indent="   ") or [""])]


def verdict(run, t):
    if run["fail"] is None or t < run["fail"]:
        return "32", "correct"
    if t == run["fail"]:
        return "31", "WRONG: " + run["msg"]
    return "2", "(task already failed)"


L, R = load(a.left), load(a.right)
TASK_NOTES = NOTES.get(f"{a.task}@{L['mode']}", NOTES.get(a.task, {}))
out(color("1", f"Replay of our saved BFCL runs, task {a.task}"))
out("Same model (Qwen3-8B), same task, same memory cap per conversation. Only the deletion rule differs.")
for side, run in (("LEFT ", L), ("RIGHT", R)):
    out(f"{side}  {run['name']}, {run['cap']}: {run['rule']}")
if a.step:
    input(color("2", "[Enter] start"))
n = max(len(L["turns"]), len(R["turns"]))
shown = [t for t in range(n) if SHOW is None or t in SHOW]
for t in shown:
    query = L["turns"][t][0] if t < len(L["turns"]) else R["turns"][t][0]
    out("-" * a.width)
    for i, w in enumerate(textwrap.wrap(" ".join(str(m.get("content", "")) for m in query), a.width - 16) or [""]):
        out((color("1", f"Turn {t}, user: ") if i == 0 else " " * 15) + hl(w))
    out(color("2", L["name"].ljust(W)) + " | " + color("2", R["name"]))
    left = describe(L["turns"][t][1]) if t < len(L["turns"]) else []
    right = describe(R["turns"][t][1]) if t < len(R["turns"]) else []
    for x, y in itertools.zip_longest(column(left), column(right), fillvalue=""):
        out(hl(x.ljust(W)) + " | " + hl(y))
    (cl, vl), (cr, vr) = verdict(L, t), verdict(R, t)
    for x, y in itertools.zip_longest(textwrap.wrap(vl, W), textwrap.wrap(vr, W), fillvalue=""):
        out(color(cl, x.ljust(W)) + " | " + color(cr, y))
    for note in TASK_NOTES.get(t, []):
        for i, w in enumerate(textwrap.wrap(note, a.width - 2) if not note.startswith("   ") else [note]):
            out(color("36", ("> " if i == 0 else "  ") + w))
    if a.step and t != shown[-1]:
        input(color("2", "[Enter] next turn"))
out("-" * a.width)
for run in (L, R):
    result = "all turns correct" if run["fail"] is None else f"failed at turn {run['fail']}"
    out(color("1", f"{run['name']}: {result}"))
