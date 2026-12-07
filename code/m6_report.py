"""M6: report table (markdown) and figures from the BFCL runs of m6_bfcl.sbatch / m6_vllm.sbatch.
    python m6_report.py results/m6/*__n200 [--out DIR]
One run folder per press and ratio (<category>__<press>__r<ratio>__n<N>, or <category>__vllm_<kv>__n<N>), all on
the same task ids. A press ending in _fp8 is the kvpress server with --fp8-cache (FP8 rounding simulated; its
sessions/A100 use the FP8 pool, 2x). Every run is compared task by task with the full-cache kvpress run (press none): b = tasks only
the full cache solves, c = tasks only this run solves, p = exact McNemar test (two-sided binomial on b + c).
+- is one standard error (binomial). freed = 1 - paged: the share of 16-token blocks vLLM could actually free.
sessions/A100 = how many sessions fit in the KV pool at their peak (see sessions_per_gpu below).
Writes m6_tables.md, m6_turns.png (turn by turn, one panel per press), m6_frontier.png (accuracy vs freed
blocks) and m6_capacity.png (accuracy vs sessions per A100) to --out (default: the parent of the first run
folder). The figures need matplotlib; the table does not.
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

# Accuracy vs sessions per A100: each press from the full cache (both with the system prompt shared) to its
# strongest compression; the grey band is the full cache +- 1 SE (points inside it are not distinguishable).
fig, ax = plt.subplots(figsize=(5.4, 3.4))
if base:
    se = math.sqrt(base["acc"] * (1 - base["acc"]) / base["n"])
    ax.axhspan(base["acc"] - se, base["acc"] + se, color=GRID, linewidth=0, zorder=0, label="Full cache ± 1 SE")
for press in presses:
    rs = ([base] if base else []) + [r for r in runs if r["press"] == press]
    xs, ys = [r["spg"] for r in rs], [r["acc"] for r in rs]
    ax.plot(xs, ys, color=HUE[press], marker=MARK[press], markersize=6, linewidth=2, markeredgecolor="white",
            markeredgewidth=1, label=PRESS_NAME[press], zorder=2)
    left = max(xs[1:], default=0) - xs[0] < 1        # SnapKV frees no blocks: its points sit on the full cache
    for r, x, y in zip(rs[1:], xs[1:], ys[1:]):
        ax.annotate(label(r["ratio"]), (x, y), textcoords="offset points", xytext=(-7, -3) if left else (6, 3),
                    ha="right" if left else "left", fontsize=7, color=MUTED)
if base:
    ax.plot([base["spg"]], [base["acc"]], marker="o", color=INK, markersize=7, linestyle="none",
            markeredgecolor="white", markeredgewidth=1, label="Full cache, system prompt shared", zorder=3)
    ax.plot([nothing_shared], [base["acc"]], marker="o", color=INK, markersize=7, linestyle="none",
            markerfacecolor="white", markeredgewidth=1.5, label="Full cache, nothing shared", zorder=3)
vl = [r for r in runs if r["press"].startswith("vllm")]
for i, r in enumerate(vl):
    ax.plot([r["spg"]], [r["acc"]], marker="D", color=MUTED, markersize=6, linestyle="none", markerfacecolor="none",
            markeredgewidth=1.5, label="vLLM, full cache" if i == 0 else None, zorder=3)
    ax.annotate(r["kv"], (r["spg"], r["acc"]), textcoords="offset points", xytext=(6, -9), fontsize=7, color=MUTED)
fs = [r for r in runs if r["press"].endswith("_fp8")]     # simulated FP8 on the kvpress server: hollow, press colour
for r in fs:
    p0 = r["press"].removesuffix("_fp8")
    ax.plot([r["spg"]], [r["acc"]], marker=MARK.get(p0, "o"), color=HUE.get(p0, INK), markersize=7, linestyle="none",
            markerfacecolor="none", markeredgewidth=1.5, label=r["name"], zorder=3)
    ax.annotate(label(r["ratio"]) + " + FP8", (r["spg"], r["acc"]), textcoords="offset points", xytext=(6, 3),
                fontsize=7, color=MUTED)
ax.set_xlabel(f"sessions per A100 40GB (KV pool {a.pool:,} tokens in BF16, 2x in FP8)")
ax.set_ylabel("BFCL multi-turn accuracy")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.grid(color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "m6_capacity.png"), dpi=200)
print("wrote", *(os.path.join(out_dir, f) for f in ("m6_tables.md", "m6_turns.png", "m6_frontier.png",
                                                    "m6_capacity.png")))
