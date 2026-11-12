"""M3: report tables (markdown) and figure from the m3_scbench_snapkv.py output files.
    python m3_report.py results/run9/results [out_dir]
For each model and task: query-aware request 1 (the question SnapKV saw), query-aware requests 2-5, and
query-agnostic over all requests, at each compression ratio. +- is one standard error (binomial).
Writes m3_tables.md and m3_scbench.png to out_dir (default: the parent of the results folder).
"""
import collections
import glob
import json
import math
import os
import sys

src = sys.argv[1]
out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(src))
RATIOS = [0, 0.25, 0.5, 0.75, 0.875]
LABEL = {0: "full", 0.25: "1.33x", 0.5: "2x", 0.75: "4x", 0.875: "8x"}
SERIES = [("aware_r1", "Query-aware, request 1"), ("aware_r2_5", "Query-aware, requests 2-5"),
          ("agnostic", "Query-agnostic, all requests")]

# hits[(model, task)][series][ratio] = list of 0/1
hits = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
for path in sorted(glob.glob(os.path.join(src, "*.jsonl"))):
    model, task, mode, r, _ = os.path.basename(path).split("__")
    ratio = float(r[1:])
    for line in open(path):
        rec = json.loads(line)
        h = hits[(model, task)]
        if mode == "query_agnostic":
            h["agnostic"][ratio].append(rec["hit"])
        elif rec["turn"] == 0:
            h["aware_r1"][ratio].append(rec["hit"])
        else:
            h["aware_r2_5"][ratio].append(rec["hit"])


def acc(v):
    return (sum(v) / len(v), math.sqrt(sum(v) / len(v) * (1 - sum(v) / len(v)) / len(v))) if v else (None, None)


# Ratio 0 is the full cache, identical in both modes (query-aware sweeps skip it), so every series takes its
# full-cache point from the query-agnostic r0 run: request 1 / requests 2-5 / all requests.
full_by_turn = {}
for path in glob.glob(os.path.join(src, "*__query_agnostic__r0__*.jsonl")):
    model, task = os.path.basename(path).split("__")[:2]
    recs = [json.loads(l) for l in open(path)]
    full_by_turn[(model, task)] = {"aware_r1": [r["hit"] for r in recs if r["turn"] == 0],
                                   "aware_r2_5": [r["hit"] for r in recs if r["turn"] > 0],
                                   "agnostic": [r["hit"] for r in recs]}
for key, ref in full_by_turn.items():
    for s, v in ref.items():
        hits[key][s][0.0] = v

lines = ["# M3: SnapKV on SCBench (kvpress 0.5.5, 50 rows, 32K context, 5 requests per row)", "",
         "Accuracy (substring hit). Full = no compression; the full-cache column for the query-aware rows is the",
         "same uncompressed run, split by request. +- one standard error.", ""]
for (model, task) in sorted(hits):
    h = hits[(model, task)]
    lines += [f"## {model}, `{task}`", "",
              "| | " + " | ".join(LABEL[r] for r in RATIOS) + " |", "|---" * (len(RATIOS) + 1) + "|"]
    for s, name in SERIES:
        cells = []
        for r in RATIOS:
            m, se = acc(h[s].get(float(r), []))
            cells.append("-" if m is None else f"{m:.2f} ± {se:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
open(os.path.join(out_dir, "m3_tables.md"), "w").write("\n".join(lines))
print("\n".join(lines))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots 1-3 of the dataviz reference palette (validated: CVD dE >= 9.2); marker shape is a second cue.
STYLE = {"aware_r1": ("#2a78d6", "o"), "aware_r2_5": ("#eb6834", "s"), "agnostic": ("#1baf7a", "^")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
keys = sorted(hits)
models, tasks = sorted({k[0] for k in keys}), sorted({k[1] for k in keys})
fig, axes = plt.subplots(len(models), len(tasks), figsize=(3.4 * len(tasks), 2.7 * len(models)),
                         sharex=True, sharey=True, squeeze=False)
x = list(range(len(RATIOS)))
for i, model in enumerate(models):
    for j, task in enumerate(tasks):
        ax = axes[i][j]
        h = hits[(model, task)]
        for s, name in SERIES:
            ys = [acc(h[s].get(float(r), []))[0] for r in RATIOS]
            ses = [acc(h[s].get(float(r), []))[1] for r in RATIOS]
            color, marker = STYLE[s]
            ax.fill_between(x, [y - e for y, e in zip(ys, ses)], [y + e for y, e in zip(ys, ses)],
                            color=color, alpha=0.12, linewidth=0)
            ax.plot(x, ys, color=color, marker=marker, markersize=5, linewidth=2, label=name,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_title(f"{model}\n{task.replace('scbench_', '')}", fontsize=9, color=INK)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks(x, [LABEL[r] for r in RATIOS])
        if j == 0:
            ax.set_ylabel("accuracy")
        if i == len(models) - 1:
            ax.set_xlabel("KV compression (SnapKV)")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(out_dir, "m3_scbench.png"), dpi=200)
print("wrote", os.path.join(out_dir, "m3_tables.md"), os.path.join(out_dir, "m3_scbench.png"))
