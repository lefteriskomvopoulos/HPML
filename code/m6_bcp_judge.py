"""M6 BrowseComp-Plus: grade m6_bcp_agent.py runs with a Qwen3-32B judge and summarize them.
    python m6_bcp_judge.py --data /scratch/$USER/bcp results/m6/<run> [results/m6/<run> ...]     # ~/envs/vllm
The judge is Qwen3-32B, as in the official evaluate_run.py and in IntentKV; the AWQ checkpoint, so it fits on one
A100 40GB. Greedy, thinking off, the BrowseComp grader prompt. Judgements are cached in <run>/judge.jsonl, so only
new runs are graded; with every run already judged, vLLM is not loaded (the summary needs no GPU).

Per run: accuracy (correct / all queries; overflow, error and max_calls count as wrong, IntentKV's "True Acc"),
completed share, evidence recall (official: |retrieved & evidence| / |evidence|), recall after k searches,
searches per query, prompt size and seconds per query.
"""
import argparse
import glob
import json
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--data", required=True)
ap.add_argument("--judge", default="Qwen/Qwen3-32B-AWQ")
a = ap.parse_args()

GRADER = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available."""

qs = {q["query_id"]: q for q in map(json.loads, open(os.path.join(a.data, "queries.jsonl")))}
runs = {d: [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "runs", "*.json")))] for d in a.runs}
judged = {}
for d in a.runs:
    jp = os.path.join(d, "judge.jsonl")
    judged[d] = {j["query_id"]: j for j in map(json.loads, open(jp))} if os.path.exists(jp) else {}

todo = [(d, r) for d, rs in runs.items() for r in rs if r["status"] == "completed" and r["query_id"] not in judged[d]]
if todo:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.judge)
    prompts = [tok.apply_chat_template([{"role": "user", "content": GRADER.format(
        question=qs[r["query_id"]]["query"], response=r["final"], correct_answer=qs[r["query_id"]]["answer"])}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False) for d, r in todo]
    llm = LLM(a.judge, max_model_len=16384, gpu_memory_utilization=0.9, seed=0)
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=1024))
    for (d, r), o in zip(todo, outs):
        text = o.outputs[0].text
        m = re.search(r"correct:\s*\**\s*(yes|no)", text, re.I)
        j = {"query_id": r["query_id"], "correct": bool(m and m.group(1).lower() == "yes"), "parse_error": not m,
             "judge_response": text}
        judged[d][r["query_id"]] = j
        with open(os.path.join(d, "judge.jsonl"), "a") as f:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")

mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
K = [1, 2, 4, 8, 16, 32]
print("| run | queries | accuracy | completed | overflow / error / max_calls | evidence recall | "
      + " | ".join(f"recall@{k} searches" for k in K) + " | searches | mean / max prompt | s/query |")
print("|---" * (9 + len(K)) + "|")
for d, rs in runs.items():
    if not rs:
        continue
    n = len(rs)
    correct = sum(judged[d].get(r["query_id"], {}).get("correct", False) for r in rs if r["status"] == "completed")
    st = lambda s: sum(r["status"] == s for r in rs)
    ev = [(r, set(qs[r["query_id"]]["evidence_docids"])) for r in rs if qs[r["query_id"]]["evidence_docids"]]

    def recall_at(k):
        return mean([len({x for s in r["steps"][:k] for x in s["docids"]} & e) / len(e) for r, e in ev])
    print(f"| {os.path.basename(os.path.normpath(d))} | {n} | {correct / n:.3f} ({correct}) | {st('completed') / n:.2f} | "
          f"{st('overflow')} / {st('error')} / {st('max_calls')} | {recall_at(10 ** 9):.3f} | "
          + " | ".join(f"{recall_at(k):.3f}" for k in K) +
          f" | {mean([r['searches'] for r in rs]):.1f} | {mean([r['max_prompt_tokens'] for r in rs]):.0f} / "
          f"{max(r['max_prompt_tokens'] for r in rs)} | {mean([r['seconds'] for r in rs]):.0f} |")
