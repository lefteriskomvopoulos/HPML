"""M6: report table (markdown) and figures from the BFCL runs of m6_bfcl.sbatch / m6_vllm.sbatch.
    python m6_report.py results/m6/*__n200 [--out DIR]
One run folder per press and ratio (<category>__<press>__r<ratio>__n<N>, or <category>__vllm_<kv>__n<N>), all on
the same task ids. A press ending in _fp8 is the kvpress server with --fp8-cache (FP8 rounding simulated; its
sessions/A100 use the FP8 pool, 2x). Every run is compared task by task with the full-cache kvpress run (press none): b = tasks only
the full cache solves, c = tasks only this run solves, p = exact McNemar test (two-sided binomial on b + c).
+- is one standard error (binomial). freed = 1 - paged: the share of 16-token blocks vLLM could actually free.
sessions/A100 = how many sessions fit in the KV pool at their peak (see sessions_per_gpu below).
Writes m6_tables.md, m6_capacity.png (accuracy vs sessions per A100, the main figure), m6_frontier.png (accuracy
vs freed blocks) and m6_turns.png (turn by turn, the full cache and each press at its strongest cap) to --out
(default: the parent of the first run folder). The figures need matplotlib; the table does not.
Final report (locally, from code/):
    python m6_report.py ../results/run10/m6/*__n200 ../results/run11/m6/*__n200 --out ../results/run11/m6_final_n200
"""
import argparse
import json
import math
import os

from m6_turns import run_summary

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", default=None)
ap.add_argument("--pool", type=int, default=137264,
                help="BF16 KV pool of one A100 40GB in tokens (M1: vLLM 0.11, Qwen3-8B, max-len 40,960); FP8 = 2x")
a = ap.parse_args()
out_dir = a.out or os.path.dirname(os.path.abspath(os.path.normpath(a.runs[0])))

PRESS_NAME = {"none": "Full cache", "snapkv": "SnapKV", "streaming_llm": "StreamingLLM",
              "turn_aware": "Turn-aware (M5)"}
KV_NAME = {"auto": "BF16", "fp8": "FP8 E4M3", "fp8_e4m3": "FP8 E4M3", "fp8_e5m2": "FP8 E5M2"}


def label(ratio):
    return "1x" if ratio == 0 else f"{1 / (1 - ratio):.3g}x"


runs = []
for d in a.runs:
    r = run_summary(d)
    if not r or not r["scored"]:
        print("skip (no result or score):", d)
        continue
    parts = r["run"].split("__")
    r["dir"], r["budget"] = d, len(parts) > 3 and parts[2].startswith("b")
    if parts[1].startswith("vllm_"):
        kv = parts[1][5:].replace("_fi", "")          # run suffixes: _fi = FlashInfer env, _calib = computed scales
        r["kv"] = KV_NAME.get(kv.replace("_calib", ""), kv) + (", calibrated" if "_calib" in kv else "")
        r["press"], r["ratio"], r["name"] = parts[1], 0.0, f"vLLM {r['kv']}, full cache"
    else:
        # budget runs (b<tokens>): compression = context / budget, stored as the equivalent ratio
        # <press>_fp8 = kvpress server with --fp8-cache (FP8 E4M3 rounding simulated): its own rows and markers
        r["press"] = parts[1]
        r["ratio"] = 1 - int(parts[2][1:]) / 40960 if parts[2].startswith("b") else float(parts[2][1:])
        p0 = r["press"].removesuffix("_fp8")
        r["name"] = PRESS_NAME.get(p0, p0) + (" + FP8 E4M3 (simulated)" if p0 != r["press"] else "")
    r["passed"] = {i for i, t in r["fail_turn"].items() if t is None}
    r["acc"] = len(r["passed"]) / r["n"]
    runs.append(r)
max_t = max(len(r["surv"]) for r in runs)
for r in runs:    # a run whose longest task has fewer turns: survival stays at its last value
    r["surv"] += [r["surv"][-1]] * (max_t - len(r["surv"]))
order = {"none": 0, "snapkv": 1, "streaming_llm": 2, "turn_aware": 3}
is_fp8 = lambda r: r["press"].startswith("vllm_fp8") or r["press"].endswith("_fp8")
runs.sort(key=lambda r: (r["press"].startswith("vllm"), order.get(r["press"].removesuffix("_fp8"), 9),
                         r["press"].endswith("_fp8"), r["ratio"]))
base = next((r for r in runs if r["press"] == "none"), None)
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")


def session_peaks(d):
    """One entry per session (the kvpress server resets its cache at each new task): [shared system prompt,
    peak own tokens with the full cache, peak own tokens this run's cache holds]. Held = 16-token blocks that
    still contain a kept token (what a paged server keeps), plus the reply being generated."""
    S, f = [], os.path.join(d, "server_requests.jsonl")
    if not os.path.exists(f):
        return S
    for line in open(f):
        q = json.loads(line)
        if q.get("overflow"):
            continue
        if q["reset"] or not S:
            S.append([0, 0, 0])
        s, g, sh = S[-1], q.get("gen_tokens") or 0, q.get("shared_tokens", 0)
        s[0] = max(s[0], sh)
        s[1] = max(s[1], q["n_total"] + g - sh)
        s[2] = max(s[2], min(q["paged_tokens"], q["n_total"]) + g - sh)
    return S


# Sessions per A100 = (KV pool - shared system prompt) / mean per-session peak of the session's own tokens: every
# session at its peak at once. The leading system prompt (the tool definitions) is held once for all sessions, as
# vLLM's prefix caching does when sessions share it; budget runs never evict it and log its size. The full cache
# gets the same sharing (mean prompt size of the budget runs: same tasks), so the budget's own gain is not mixed
# with the sharing's; nothing_shared is the full cache without it. Ratio runs compress the prompt too: nothing
# shared. vLLM runs (8 threads, no per-session log) use the kvpress full-cache footprint, FP8 = 2x the pool.
for r in runs:
    r["S"] = [] if r["press"].startswith("vllm") else session_peaks(r["dir"])
SH = mean([s[0] for r in runs if r["budget"] for s in r["S"]]) if any(r["budget"] for r in runs) else 0.0
full_own = mean([s[1] for s in base["S"]]) - SH if base else float("nan")
nothing_shared = a.pool / (full_own + SH)
for r in runs:
    pool = a.pool * (2 if is_fp8(r) else 1)
    if r["press"] in ("none", "none_fp8") or r["press"].startswith("vllm"):
        r["spg"] = (pool - SH) / full_own
    else:
        r["spg"] = (pool - mean([s[0] for s in r["S"]])) / mean([s[2] for s in r["S"]])


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


lines = ["# M6: KV compression on BFCL multi-turn (Qwen3-8B, thinking off, greedy)", "",
         f"{base['run'].split('__')[0] if base else ''}, {runs[0]['n']} tasks. Accuracy = BFCL multi-turn accuracy "
         "(all turns correct). b / c = tasks only the full cache / only this run solves; p = exact McNemar test "
         "against the full-cache kvpress run. kept = cache slots / tokens seen; freed = share of 16-token blocks "
         "with no kept token (what a paged server could reuse). sessions/A100 = sessions that fit in one A100's KV "
         f"pool ({a.pool:,} tokens in BF16, 2x in FP8) with each at its peak; the system prompt (tool definitions) "
         "is held once for all sessions, as prefix caching does; the full cache and the vLLM runs get the same "
         f"sharing (full cache with nothing shared: {nothing_shared:.1f}).", "",
         "| method | compression | accuracy | Δ vs full | b / c | p | after turn 0 | kept | freed | sessions/A100 "
         "| s/task |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in runs:
    se = math.sqrt(r["acc"] * (1 - r["acc"]) / r["n"])
    if base and r is not base:
        common = set(r["fail_turn"]) & set(base["fail_turn"])
        b = len((base["passed"] - r["passed"]) & common)
        c = len((r["passed"] - base["passed"]) & common)
        delta, bc, p = f"{r['acc'] - base['acc']:+.3f}", f"{b} / {c}", f"{mcnemar(b, c):.3g}"
    else:
        delta, bc, p = "", "", ""
    lines.append(f"| {r['name']} | {label(r['ratio'])} | {r['acc']:.3f} ± {se:.3f} | {delta} | {bc} | {p} | "
                 f"{r['surv'][0]:.2f} | {r['kept']:.2f} | {1 - r['paged']:.2f} | {r['spg']:.1f} | "
                 f"{r['s_per_task']:.0f} |")
lines += ["", "## Fraction of tasks still correct after each turn", "",
          "| method | compression | " + " | ".join(f"turn {k}" for k in range(max_t)) + " |",
          "|---|---" + "|---" * max_t + "|"]
for r in runs:
    s = [f"{x:.2f}" for x in r["surv"]]
    lines.append(f"| {r['name']} | {label(r['ratio'])} | " + " | ".join(s) + " |")
lines += ["", "Inference errors (malformed tool calls, prompts over 40,960 tokens) count as failing at turn 0, "
          "since BFCL does not record their turn; final accuracy is unaffected."]
os.makedirs(out_dir, exist_ok=True)
open(os.path.join(out_dir, "m6_tables.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

try:
    import matplotlib
except ImportError:
    raise SystemExit("matplotlib not installed: table only. uv pip install --python ~/envs/bfcl/bin/python matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

# One hue per press (dataviz reference palette, CVD-checked), told apart also by marker and line style. Full cache =
# ink. Hollow marker = FP8 E4M3. Every figure keeps its legend outside the plot and labels points directly.
INK, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#ecebe6"
HUE = {"snapkv": "#2a78d6", "streaming_llm": "#eb6834", "turn_aware": "#1baf7a"}
MARK = {"snapkv": "o", "streaming_llm": "s", "turn_aware": "^"}
LS = {"snapkv": "-.", "streaming_llm": "--", "turn_aware": "-"}
NAME = {"snapkv": "SnapKV", "streaming_llm": "StreamingLLM", "turn_aware": "Turn-aware (M5, ours)"}
SHORT = {"none": "Full cache", "snapkv": "SnapKV", "streaming_llm": "StreamingLLM", "turn_aware": "M5"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

presses = [p for p in ("snapkv", "streaming_llm", "turn_aware") if any(r["press"] == p for r in runs)]
by_press = {p: sorted((r for r in runs if r["press"] == p), key=lambda r: r["ratio"]) for p in presses}
frees = {p: max(1 - r["paged"] for r in by_press[p]) > 0.01 for p in presses}    # SnapKV frees no blocks
fp8_runs = [r for r in runs if r["press"].endswith("_fp8")]
se = math.sqrt(base["acc"] * (1 - base["acc"]) / base["n"]) if base else 0.0


def fp8_name(r):
    p0 = r["press"].removesuffix("_fp8")
    return SHORT.get(p0, p0) + ("" if r["ratio"] == 0 else " " + label(r["ratio"])) + " + FP8 (simulated)"


def tradeoff(fname, xof, xlabel, xfmt=None, extra=False):
    """Accuracy against xof(run). Presses that free blocks: one line each from the full cache through their caps,
    each cap labelled once under its lowest point (and above any point 2+ points higher). Presses that free nothing
    (SnapKV): markers only, since their points sit on the full cache. extra: the full cache with nothing shared,
    the vLLM runs and the simulated-FP8 runs, labelled directly."""
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    handles, xs = [], [xof(r) for r in runs if not r["press"].startswith("vllm") or extra]
    xmax = max(xs + ([nothing_shared] if extra else []))
    if base:
        ax.axhspan(base["acc"] - se, base["acc"] + se, color=BAND, linewidth=0, zorder=0)
        handles.append(Patch(color=BAND, label="Full cache ± 1 standard error"))
    lines = [p for p in presses if frees[p]]
    for p in lines:
        rs = ([base] if base else []) + by_press[p]
        ax.plot([xof(r) for r in rs], [r["acc"] for r in rs], color=HUE[p], linestyle=LS[p], linewidth=2.2,
                marker=MARK[p], markersize=7, markeredgecolor="white", markeredgewidth=1, zorder=2)
        handles.append(Line2D([], [], color=HUE[p], linestyle=LS[p], linewidth=2.2, marker=MARK[p], markersize=7,
                              markeredgecolor="white", label=NAME[p]))
    caps = {}
    for p in lines:
        for r in by_press[p]:
            caps.setdefault(r["ratio"], []).append(r)
    for ratio, rs in caps.items():
        lo = min(rs, key=lambda r: r["acc"])
        ax.annotate(label(ratio), (xof(lo), lo["acc"]), textcoords="offset points", xytext=(0, -16), ha="center",
                    fontsize=9, color=MUTED)
        for r in rs:
            if r["acc"] - lo["acc"] >= 0.02:
                ax.annotate(label(ratio), (xof(r), r["acc"]), textcoords="offset points", xytext=(0, 9),
                            ha="center", fontsize=9, color=MUTED)
    for p in (p for p in presses if not frees[p]):
        rs = by_press[p]
        ax.plot([xof(r) for r in rs], [r["acc"] for r in rs], color=HUE[p], marker=MARK[p], markersize=6,
                linestyle="none", markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        handles.append(Line2D([], [], color=HUE[p], marker=MARK[p], markersize=6, linestyle="none",
                              label=f"{NAME[p]} {label(rs[0]['ratio'])} to {label(rs[-1]['ratio'])}: frees no blocks"))
    if base:
        # drawn large, so it shows as a ring around SnapKV's points, which sit on it
        ax.plot([xof(base)], [base["acc"]], marker="o", color=INK, markersize=11, linestyle="none",
                markeredgecolor="white", zorder=3)
        handles.append(Line2D([], [], marker="o", color=INK, markersize=9, linestyle="none", markeredgecolor="white",
                              label="Full cache" + (", tool list stored once" if extra else "")))
    if extra and base:
        ax.plot([nothing_shared], [base["acc"]], marker="o", color="#a3a19b", markeredgecolor=INK, markersize=9,
                markeredgewidth=1.2, linestyle="none", zorder=3)
        ax.annotate("nothing shared", (nothing_shared, base["acc"]), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9, color=MUTED)
        handles.append(Line2D([], [], marker="o", color="#a3a19b", markeredgecolor=INK, markersize=9,
                              markeredgewidth=1.2, linestyle="none", label="Full cache, nothing shared"))
    if extra:
        vl = [r for r in runs if r["press"].startswith("vllm")]
        for r in vl:
            ax.plot([xof(r)], [r["acc"]], marker="D", color=MUTED, markerfacecolor="white" if is_fp8(r) else MUTED,
                    markersize=7, markeredgewidth=1.6, linestyle="none", zorder=3)
            ax.annotate(f"vLLM {r['kv']}", (xof(r), r["acc"]), textcoords="offset points", xytext=(9, -3),
                        fontsize=9, color=MUTED)
        if vl:
            handles.append(Line2D([], [], marker="D", color=MUTED, markerfacecolor="white", markersize=7,
                                  markeredgewidth=1.6, linestyle="none", label="vLLM, full cache (hollow: FP8)"))
        for r in fp8_runs:
            p0 = r["press"].removesuffix("_fp8")
            x, right = xof(r), xof(r) < 0.8 * xmax
            ax.plot([x], [r["acc"]], marker=MARK.get(p0, "o"), color=HUE.get(p0, INK), markerfacecolor="white",
                    markersize=8, markeredgewidth=1.8, linestyle="none", zorder=3)
            ax.annotate(fp8_name(r), (x, r["acc"]), textcoords="offset points", xytext=(9, -3) if right else (-10, -3),
                        ha="left" if right else "right", fontsize=9, color=MUTED)
        if fp8_runs:
            handles.append(Line2D([], [], marker="o", color=INK, markerfacecolor="white", markersize=8,
                                  markeredgewidth=1.8, linestyle="none", label="Full cache + FP8 E4M3 (hollow: FP8)"))
    ys = [r["acc"] for r in runs] + ([base["acc"] - se, base["acc"] + se] if base else [])
    ax.set_ylim(max(0.0, min(ys) - 0.025), max(ys) + 0.015)
    ax.set_xlim(min(0.0, min(xs)) - 0.02 * xmax, 1.08 * xmax)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if xfmt:
        ax.xaxis.set_major_formatter(xfmt)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("BFCL accuracy (all turns correct)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(os.path.join(out_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)


# Accuracy vs sessions per A100 (the main figure) and vs the share of blocks a paged server could free
tradeoff("m6_capacity.png", lambda r: r["spg"],
         f"conversations per A100 40GB (KV pool {a.pool:,} tokens in BF16, 2x in FP8)", extra=True)
tradeoff("m6_frontier.png", lambda r: 1 - r["paged"], "share of KV blocks a paged server could free",
         xfmt=PercentFormatter(1.0, decimals=0))

# Turn by turn: the full cache and each press at its strongest cap (plus the simulated-FP8 eviction runs), so
# every line is visible; all caps are in m6_tables.md. Legend sorted by final accuracy, top to bottom.
sel = [(base, INK, "-", "o", True, "Full cache")] if base else []
for p in presses:
    r = by_press[p][-1]
    sel.append((r, HUE[p], LS[p], MARK[p], True, f"{SHORT[p]} {label(r['ratio'])}" + (" (ours)" if p == "turn_aware" else "")))
for r in fp8_runs:
    p0 = r["press"].removesuffix("_fp8")
    if p0 != "none":
        sel.append((r, HUE.get(p0, INK), ":", MARK.get(p0, "o"), False, fp8_name(r)))
fig, ax = plt.subplots(figsize=(9.0, 4.2))
for r, c, ls, m, filled, name in sorted(sel, key=lambda s: -s[0]["acc"]):
    ax.plot(range(max_t), r["surv"], color=c, linestyle=ls, linewidth=2, marker=m, markersize=6,
            markerfacecolor=c if filled else "white", markeredgecolor="white" if filled else c,
            markeredgewidth=1 if filled else 1.6, label=f"{name}: {r['acc']:.1%}")
ax.set_xlabel("turn")
ax.set_ylabel("share of tasks still fully correct")
ax.set_xticks(range(max_t))
ax.set_ylim(0, max(r["surv"][0] for r, *_ in sel) + 0.05)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="strongest cap per method",
          title_fontsize=9)
fig.savefig(os.path.join(out_dir, "m6_turns.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote", *(os.path.join(out_dir, f) for f in ("m6_tables.md", "m6_turns.png", "m6_frontier.png",
                                                    "m6_capacity.png")))
