"""M6: accuracy turn by turn and cache size for BFCL runs on the kvpress server.

    python m6_turns.py results/m6/<run> [results/m6/<run> ...]      # one BFCL project root per run

BFCL's multi-turn checker stops at the first turn whose state or execution results differ from the ground truth, so
each task has a first failing turn (or none). The table gives the fraction of tasks still correct after turn k: the
last column is the BFCL accuracy. The failing turn comes from the checker's message ("... for turn N") or, for state
mismatches, from the number of turns it executed (len(execution_result) - 1). Anything else (inference errors) is
counted as failing at turn 0 and listed in the "other" column; "over 40K" counts the requests the server rejected
because the history passed --max-model-len (BFCL then fails the task with an inference error, as with vLLM).

Cache columns come from the server's server_requests.jsonl, averaged over all requests (one per agent step):
kept = cache slots / tokens seen; paged = 16-token blocks still holding a kept token / tokens seen (what vLLM could
not free; about 1 for token-level eviction).
"""
import glob
import json
import os
import re
import sys


def first_fail(err):
    msg = err.get("error_message", "")
    msg = " ".join(msg) if isinstance(msg, list) else str(msg)
    m = re.search(r"for turn (\d+)", msg)
    if m:
        return int(m.group(1)), False
    # force_terminated (step limit hit): the result has N complete turns, so turn N failed
    m = re.search(r"length of the model result turns \((\d+)\)", msg)
    if m:
        return int(m.group(1)), False
    ex = err.get("execution_result") or (err.get("details") or {}).get("execution_result")
    if isinstance(ex, list) and ex:
        return len(ex) - 1, False
    return 0, True


def run_summary(root):
    res = glob.glob(os.path.join(root, "result", "*", "multi_turn", "*_result.json"))
    sc = glob.glob(os.path.join(root, "score", "*", "multi_turn", "*_score.json"))
    if not res:
        return None
    n_turns = {}
    for line in open(res[0]):
        e = json.loads(line)
        n_turns[e["id"]] = len(e["result"]) if isinstance(e["result"], list) else 1
    fails, other = {}, 0
    if sc:
        for line in list(open(sc[0]))[1:]:
            e = json.loads(line)
            t, unknown = first_fail(e.get("error", {}))
            fails[e["id"]] = t
            other += unknown
    max_t = max(n_turns.values())
    surv = [sum(1 for i in n_turns if fails.get(i, max_t) > k) / len(n_turns) for k in range(max_t)]
    reqs = [json.loads(l) for l in open(os.path.join(root, "server_requests.jsonl"))] \
        if os.path.exists(os.path.join(root, "server_requests.jsonl")) else []
    overflow = sum(1 for r in reqs if r.get("overflow"))
    reqs = [r for r in reqs if not r.get("overflow")]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {"run": os.path.basename(os.path.normpath(root)), "n": len(n_turns), "scored": bool(sc),
            "fail_turn": {i: fails.get(i) for i in n_turns}, "surv": surv, "other": other,
            "kept": mean([r["cache_len"] / r["n_total"] for r in reqs]),
            "paged": mean([min(r["paged_tokens"], r["n_total"]) / r["n_total"] for r in reqs]),
            "max_hist": max([r["n_total"] for r in reqs], default=0),
            "resets": sum(r["reset"] for r in reqs), "requests": len(reqs), "overflow": overflow,
            "s_per_task": (sum(r["prefill_s"] + r["decode_s"] for r in reqs) / len(n_turns)) if reqs else float("nan")}


if __name__ == "__main__":
    rows = [r for r in (run_summary(d) for d in sys.argv[1:]) if r]
    max_t = max(len(r["surv"]) for r in rows)
    print("| run | tasks | " + " | ".join(f"after turn {k}" for k in range(max_t)) +
          " | other | over 40K | kept | paged | max history | resets/requests | s/task |")
    print("|---" * (max_t + 9) + "|")
    for r in rows:
        s = [f"{x:.2f}" for x in r["surv"]] + [""] * (max_t - len(r["surv"]))
        print(f"| {r['run']} | {r['n']}{'' if r['scored'] else ' (unscored)'} | " + " | ".join(s) +
              f" | {r['other']} | {r['overflow']} | {r['kept']:.2f} | {r['paged']:.2f} | {r['max_hist']} | "
              f"{r['resets']}/{r['requests']} | {r['s_per_task']:.0f} |")
