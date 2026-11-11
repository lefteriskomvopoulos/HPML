"""M3: SnapKV eviction (kvpress) on SCBench's shared-context, multi-request setting.

Each SCBench row is one long context plus several follow-up requests about it. The context is prefilled
once, SnapKV evicts from it, and every request is then answered against that same compressed cache
(the kvpress pipeline appends each question and strips it and its answer from the cache afterwards).

--mode query_agnostic   compress the context alone; SnapKV's observation window is the context's tail
--mode query_aware      append request 1 to the context before compressing (SnapKV as published, and as
                        SCBench runs it); requests 2..n then reuse a cache selected for request 1.
                        Request i >= 2 is sent as a new user turn after request 1 and its gold answer;
                        without that, request i lands in the same user message as request 1 and the model
                        answers request 1 again (seen with Qwen2.5-7B, job 28610).
SCBench's headline finding is that query-aware eviction holds on request 1 and drops on later requests,
so the score is reported per request index.

Local smoke test (CPU/MPS, small model, truncated context):
    python m3_scbench_snapkv.py --model Qwen/Qwen3-0.6B --task scbench_kv --limit 2 --max-context 4096 \
        --press snapkv --ratio 0.5 --out results/m3_smoke.jsonl
"""
import argparse
import json
import time

import torch
from datasets import load_dataset
from transformers import pipeline

from kvpress import SnapKVPress

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--task", default="scbench_kv", help="an SCBench config, e.g. scbench_kv, scbench_qa_eng")
ap.add_argument("--press", default="snapkv", choices=["none", "snapkv"])
ap.add_argument("--ratio", type=float, default=0.5, help="fraction of context KV pairs evicted")
ap.add_argument("--window", type=int, default=64, help="SnapKV observation window (tokens)")
ap.add_argument("--kernel", type=int, default=5, help="SnapKV pooling kernel")
ap.add_argument("--mode", default="query_aware", choices=["query_aware", "query_agnostic"])
ap.add_argument("--limit", type=int, default=None, help="first N rows only")
ap.add_argument("--max-context", type=int, default=131072, help="context is truncated to this many tokens")
ap.add_argument("--max-new-tokens", type=int, default=128)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                ("mps" if torch.backends.mps.is_available() else "cpu"))
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = load_dataset("microsoft/SCBench", a.task, split="test")
if a.limit:
    rows = rows.select(range(min(a.limit, len(rows))))

model_kwargs = {"dtype": torch.bfloat16 if a.device == "cuda" else torch.float32}
if a.device == "cuda":
    try:
        import flash_attn  # noqa: F401
        model_kwargs["attn_implementation"] = "flash_attention_2"
    except ImportError:
        model_kwargs["attn_implementation"] = "sdpa"
pipe = pipeline("kv-press-text-generation", model=a.model, device=a.device, model_kwargs=model_kwargs)
press = SnapKVPress(compression_ratio=a.ratio, window_size=a.window, kernel_size=a.kernel) \
    if a.press == "snapkv" else None


def chat_bridges(tok):
    """Template text that closes user turn 1 and opens assistant turn 1, and that closes it and opens user turn 2."""
    msgs = [{"role": "user", "content": "<<U>>"}, {"role": "assistant", "content": "<<A>>"},
            {"role": "user", "content": "<<Q>>"}]
    s = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    return s.split("<<U>>")[1].split("<<A>>")[0], s.split("<<A>>")[1].split("<<Q>>")[0]


to_assistant, to_user = chat_bridges(pipe.tokenizer)


def gold_list(ans):
    """SCBench answers are strings; some tasks encode a list of acceptable answers as JSON."""
    try:
        v = json.loads(ans)
        return [str(x) for x in v] if isinstance(v, list) else [str(v)]
    except (json.JSONDecodeError, TypeError):
        return [str(ans)]


# Thinking off in every condition, as in M1/M2.
t_all = time.time()
with open(a.out, "w") as f:
    for row in rows:
        turns = row["multi_turns"]
        qs = [t["input"] for t in turns]
        # Truncate the raw context ourselves: the pipeline truncates after request 1 is appended (query_aware),
        # which would cut request 1 off. Keeping the head matches the pipeline's own truncation.
        ids = pipe.tokenizer.encode(row["context"], add_special_tokens=False)
        context = pipe.tokenizer.decode(ids[:a.max_context]) if len(ids) > a.max_context else row["context"]
        if a.mode == "query_aware":
            a1 = gold_list(turns[0]["answer"])[0]
            ctx, qs_run = context + qs[0], [""] + [to_assistant + a1 + to_user + q for q in qs[1:]]
        else:
            ctx, qs_run = context, qs
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = pipe(ctx, questions=qs_run, press=press, max_new_tokens=a.max_new_tokens,
                   max_context_length=a.max_context + 4096, enable_thinking=False)
        dt = time.time() - t0
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device == "cuda" else None
        for i, (t, pred) in enumerate(zip(turns, out["answers"])):
            gold = gold_list(t["answer"])
            # Substring hit: SCBench's metric for the retrieval tasks (kv, prefix_suffix, vt, repoqa).
            # Other tasks need SCBench's own scorer, run on the saved predictions.
            hit = any(g.strip().lower() in pred.lower() for g in gold)
            rec = {"task": a.task, "id": row["id"], "turn": i, "press": a.press, "ratio": a.ratio,
                   "mode": a.mode, "ctx_tokens": min(len(ids), a.max_context),
                   "pred": pred, "gold": gold, "hit": hit, "row_s": round(dt, 1),
                   "peak_gib": peak}
            f.write(json.dumps(rec) + "\n")
            print(f"id={row['id']} turn={i} hit={hit} pred={pred[:80]!r}")

print(f"\n{len(rows)} rows in {time.time() - t_all:.0f}s -> {a.out}")
