"""M6: report table (markdown) and figures from the BFCL runs of m6_bfcl.sbatch / m6_vllm.sbatch.
    python m6_report.py results/m6/*__n200 [--out DIR]
One run folder per press and ratio (<category>__<press>__r<ratio>__n<N>, or <category>__vllm_<kv>__n<N>), all on
the same task ids. Every run is compared task by task with the full-cache kvpress run (press none): b = tasks only
the full cache solves, c = tasks only this run solves, p = exact McNemar test (two-sided binomial on b + c).
+- is one standard error (binomial). freed = 1 - paged: the share of 16-token blocks vLLM could actually free.
Writes m6_tables.md, m6_turns.png (turn by turn, one panel per press) and m6_frontier.png (accuracy vs freed
blocks) to --out (default: the parent of the first run folder). The figures need matplotlib; the table does not.
"""
import argparse
import math
import os

from m6_turns import run_summary

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", default=None)
a = ap.parse_args()
out_dir = a.out or os.path.dirname(os.path.abspath(os.path.normpath(a.runs[0])))

PRESS_NAME = {"none": "Full cache", "snapkv": "SnapKV", "streaming_llm": "StreamingLLM",
              "turn_aware": "Turn-aware (M5)"}


def label(ratio):
    return "1x" if ratio == 0 else f"{1 / (1 - ratio):.3g}x"


runs = []
for d in a.runs:
    r = run_summary(d)
    if not r or not r["scored"]:
        print("skip (no result or score):", d)
        continue
    parts = r["run"].split("__")
    if parts[1].startswith("vllm_"):
        r["press"], r["ratio"], r["name"] = parts[1], 0.0, f"vLLM ({parts[1][5:]}), full cache"
    else:
        # budget runs (b<tokens>): compression = context / budget, stored as the equivalent ratio
        r["press"] = parts[1]
        r["ratio"] = 1 - int(parts[2][1:]) / 40960 if parts[2].startswith("b") else float(parts[2][1:])
        r["name"] = PRESS_NAME.get(r["press"], r["press"])
    r["passed"] = {i for i, t in r["fail_turn"].items() if t is None}
    r["acc"] = len(r["passed"]) / r["n"]
    runs.append(r)
max_t = max(len(r["surv"]) for r in runs)
for r in runs:    # a run whose longest task has fewer turns: survival stays at its last value
    r["surv"] += [r["surv"][-1]] * (max_t - len(r["surv"]))
order = {"none": 0, "snapkv": 1, "streaming_llm": 2, "turn_aware": 3}
runs.sort(key=lambda r: (r["press"].startswith("vllm"), order.get(r["press"], 9), r["ratio"]))
base = next((r for r in runs if r["press"] == "none"), None)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


lines = ["# M6: KV compression on BFCL multi-turn (Qwen3-8B, thinking off, greedy)", "",
         f"{base['run'].split('__')[0] if base else ''}, {runs[0]['n']} tasks. Accuracy = BFCL multi-turn accuracy "
         "(all turns correct). b / c = tasks only the full cache / only this run solves; p = exact McNemar test "
         "against the full-cache kvpress run. kept = cache slots / tokens seen; freed = share of 16-token blocks "
         "with no kept token (what a paged server could reuse).", "",
         "| method | compression | accuracy | Δ vs full | b / c | p | after turn 0 | kept | freed | s/task |",
         "|---|---|---|---|---|---|---|---|---|---|"]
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
                 f"{r['surv'][0]:.2f} | {r['kept']:.2f} | {1 - r['paged']:.2f} | {r['s_per_task']:.0f} |")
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

# Dataviz reference palette: categorical slots 1-2 per press (validated, CVD dE 24.7); within a press the
# compression ratio is ordinal, so one hue light -> dark (blue / orange ramps, steps 300-650). Full cache = ink.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
HUE = {"snapkv": "#2a78d6", "streaming_llm": "#eb6834", "turn_aware": "#1baf7a"}
RAMP = {"snapkv": ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"],
        "streaming_llm": ["#f5a47f", "#f08455", "#eb6834", "#c4501f", "#94391a"],
        "turn_aware": ["#7fd6b4", "#4cc596", "#1baf7a", "#148a60", "#0d6646"]}
MARK = {"snapkv": "o", "streaming_llm": "s", "turn_aware": "^"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

presses = [p for p in ("snapkv", "streaming_llm", "turn_aware") if any(r["press"] == p for r in runs)]
fig, axes = plt.subplots(1, len(presses), figsize=(3.6 * len(presses), 3.0), sharey=True, squeeze=False)
for ax, press in zip(axes[0], presses):
    if base:
        ax.plot(range(len(base["surv"])), base["surv"], color=INK, linestyle="--", linewidth=2, label="full cache")
    rs = [r for r in runs if r["press"] == press]
    ramp = RAMP[press][-len(rs):] if len(rs) <= len(RAMP[press]) else RAMP[press]
    for r, color in zip(rs, ramp):
        ax.plot(range(len(r["surv"])), r["surv"], color=color, marker=MARK[press], markersize=5, linewidth=2,
                markeredgecolor="white", markeredgewidth=1, label=label(r["ratio"]))
    ax.set_title(PRESS_NAME[press], fontsize=10, color=INK)
    ax.set_xlabel("turn")
    ax.set_xticks(range(max_t))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, title="compression", title_fontsize=8)
axes[0][0].set_ylabel("tasks still correct")
axes[0][0].set_ylim(bottom=0)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "m6_turns.png"), dpi=200)

fig, ax = plt.subplots(figsize=(5.0, 3.4))
for press in presses:
    rs = ([base] if base else []) + [r for r in runs if r["press"] == press]
    xs, ys = [1 - r["paged"] for r in rs], [r["acc"] for r in rs]
    ax.plot(xs, ys, color=HUE[press], marker=MARK[press], markersize=6, linewidth=2, markeredgecolor="white",
            markeredgewidth=1, label=PRESS_NAME[press])
    # SnapKV's points sit on x = 0 (nothing freed): label them on the left, the others on the right
    left = max(xs[1:], default=1) < 0.1
    for r, x, y in zip(rs[1:], xs[1:], ys[1:]):
        ax.annotate(label(r["ratio"]), (x, y), textcoords="offset points", xytext=(-7, -3) if left else (6, 3),
                    ha="right" if left else "left", fontsize=7, color=MUTED)
if base:
    ax.plot([0], [base["acc"]], marker="o", color=INK, markersize=7, linestyle="none", markeredgecolor="white",
            markeredgewidth=1, label="Full cache (kvpress server)", zorder=3)
for r in runs:
    if r["press"].startswith("vllm"):
        ax.plot([1 - r["paged"]], [r["acc"]], marker="D", color=MUTED, markersize=6, linestyle="none",
                markerfacecolor="none", markeredgewidth=1.5, label=r["name"], zorder=3)
ax.set_xlabel("KV blocks a paged server can free")
ax.set_ylabel("BFCL multi-turn accuracy")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlim(-0.12, 1.0)
ax.set_ylim(bottom=0)
ax.grid(color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "m6_frontier.png"), dpi=200)
print("wrote", *(os.path.join(out_dir, f) for f in ("m6_tables.md", "m6_turns.png", "m6_frontier.png")))
