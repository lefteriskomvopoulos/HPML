"""M3: SnapKV eviction (kvpress) on SCBench's shared-context, multi-request setting.

Each SCBench row is one long context plus several follow-up requests about it. The context is prefilled
once, SnapKV evicts from it, and every request is then answered against that same compressed cache
(the kvpress pipeline appends each question and strips it and its answer from the cache afterwards).

--mode query_agnostic   compress the context alone; SnapKV's observation window is the context's tail
--mode query_aware      append request 1 to the context before compressing, so SnapKV's observation window
                        ends with it (SnapKV as published, and as SCBench runs it). Request 1 is then dropped
                        from the cache, and all requests, request 1 included, are asked exactly as in
                        query_agnostic mode: the two modes differ only in which context tokens are kept.
                        (Asking request i after request 1 in the prompt failed both ways: Qwen2.5 answered
                        request 1 again, job 28610; with request 1's answer in between, Qwen3 copied it, run 9.)
SCBench's headline finding is that query-aware eviction holds on request 1 and drops on later requests,
so the score is reported per request index.

Contexts are ~170K tokens; --max-context crops them. SCBench orders rows by needle depth (row 0 has its answers in
the first 400 characters), so cutting the tail would delete the answer of most rows. Instead the crop keeps the
first 256 tokens (task header) plus a window around the row's answers, placed so the answers keep their relative
depth. Rows whose answers cannot be found in the context (QA, summary, choice) keep the head. --limit takes
evenly spaced rows, so all depths are covered.

scbench_prefix_suffix requests get the answer prefix "The word is: ": without it Qwen3 writes a step-by-step plan
and runs out of tokens before naming the word (0/250 with no compression). Applied to every model.

Local smoke test (CPU/MPS, small model, truncated context):
    python m3_scbench_snapkv.py --model Qwen/Qwen3-0.6B --task scbench_kv --limit 2 --max-context 4096 \
        --press snapkv --ratio 0.5 --out results/m3_smoke.jsonl
"""
import argparse
import bisect
import json
import time
from dataclasses import dataclass

import torch
from datasets import load_dataset
from transformers import pipeline

from kvpress import SnapKVPress
from kvpress.utils import compute_n_kept

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--task", default="scbench_kv", help="an SCBench config, e.g. scbench_kv, scbench_qa_eng")
ap.add_argument("--press", default="snapkv", choices=["none", "snapkv"])
ap.add_argument("--ratio", type=float, default=0.5, help="fraction of context KV pairs evicted")
ap.add_argument("--window", type=int, default=64, help="SnapKV observation window (tokens)")
ap.add_argument("--kernel", type=int, default=5, help="SnapKV pooling kernel")
ap.add_argument("--mode", default="query_aware", choices=["query_aware", "query_agnostic"])
ap.add_argument("--limit", type=int, default=None, help="N evenly spaced rows (rows are ordered by needle depth)")
ap.add_argument("--max-context", type=int, default=131072, help="context is cropped to this many tokens")
ap.add_argument("--max-new-tokens", type=int, default=128)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                ("mps" if torch.backends.mps.is_available() else "cpu"))
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = load_dataset("microsoft/SCBench", a.task, split="test")
if "id" not in rows.column_names:                       # scbench_prefix_suffix has none
    rows = rows.add_column("id", list(range(len(rows))))
if a.limit and a.limit < len(rows):
    rows = rows.select(sorted({round(i * (len(rows) - 1) / max(a.limit - 1, 1)) for i in range(a.limit)}))

model_kwargs = {"dtype": torch.bfloat16 if a.device == "cuda" else torch.float32}
if a.device == "cuda":
    try:
        import flash_attn  # noqa: F401
        model_kwargs["attn_implementation"] = "flash_attention_2"
    except ImportError:
        model_kwargs["attn_implementation"] = "sdpa"
pipe = pipeline("kv-press-text-generation", model=a.model, device=a.device, model_kwargs=model_kwargs)


@dataclass
class QueryAwareSnapKVPress(SnapKVPress):
    """SnapKV scored with a window that ends with the last n_question prefilled tokens (request 1), which are then
    dropped: only context tokens are kept, in their original order (ScorerPress keeps them in score order)."""
    n_question: int = 0

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        n_ctx = keys.shape[2] - self.n_question
        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)[..., :n_ctx]
        idx = scores.topk(compute_n_kept(n_ctx, self.compression_ratio), dim=-1).indices.sort(dim=-1).values
        idx = idx.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)
        return keys.gather(2, idx).contiguous(), values.gather(2, idx).contiguous()


# query_aware always uses the press, also at ratio 0: it still has to drop request 1.
if a.mode == "query_aware":
    press = QueryAwareSnapKVPress(compression_ratio=a.ratio, window_size=a.window, kernel_size=a.kernel)
    # The pipeline positions requests after the full prefill; shift them back over the dropped request 1, so
    # ratio 0 is the same computation as query_agnostic.
    _generate_answer = pipe.generate_answer
    pipe.generate_answer = lambda question_ids, cache, context_length, max_new_tokens: _generate_answer(
        question_ids, cache, context_length - press.n_question, max_new_tokens)
elif a.press == "snapkv":
    press = SnapKVPress(compression_ratio=a.ratio, window_size=a.window, kernel_size=a.kernel)
else:
    press = None
answer_prefix = "The word is: " if a.task == "scbench_prefix_suffix" else ""


HEAD = 256


def crop(ctx, golds, tok, n):
    """Crop ctx to n tokens: the first HEAD tokens + a window holding the answers at their original relative depth.
    If the answers are spread wider than one window (prefix_suffix, repoqa), keep an equal slice around each answer
    instead, in their original order. Returns (text, tokens, method, depth); method is "full", "needle",
    "slices" or "head" (answers not found)."""
    enc = tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
    ids, starts = enc["input_ids"], [o[0] for o in enc["offset_mapping"]]
    # Short golds (choice letters, numbers) would match anywhere, so only long ones locate the needle.
    spans = [(i, i + len(g)) for g in golds if len(g) >= 20 for i in [ctx.find(g)] if i >= 0]
    if len(ids) <= n:
        return ctx, len(ids), "full", None
    if not spans:
        return tok.decode(ids[:n]), n, "head", None
    tok_span = lambda s, e: (max(bisect.bisect_right(starts, s) - 1, 0), bisect.bisect_left(starts, e))
    lo, hi = tok_span(min(s for s, _ in spans), max(e for _, e in spans))
    depth = (lo + hi) / 2 / len(ids)
    w = n - HEAD
    if hi - lo > w:
        k = w // len(spans)
        keep = set(range(HEAD))
        for s, e in spans:
            a, b = tok_span(s, e)
            c = max(min((a + b) // 2 - k // 2, a), HEAD)
            keep.update(range(c, min(c + k, len(ids))))
        idx = sorted(keep)[:n]
        pieces, cur = [], [idx[0]]
        for j in idx[1:]:
            if j != cur[-1] + 1:
                pieces.append(cur); cur = []
            cur.append(j)
        pieces.append(cur)
        text = "\n".join(tok.decode([ids[j] for j in p]) for p in pieces)
        return text, len(idx), "slices", round(depth, 3)
    start = int((lo + hi) / 2 - depth * w)
    start = min(max(start, hi - w, HEAD), lo, len(ids) - w)
    return tok.decode(ids[:HEAD]) + tok.decode(ids[start:start + w]), n, "needle", round(depth, 3)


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
        # Crop here, not in the pipeline: it truncates after request 1 is appended (query_aware) and keeps the head.
        golds = [g for t in turns for g in gold_list(t["answer"])]
        context, ctx_tokens, how, depth = crop(row["context"], golds, pipe.tokenizer, a.max_context)
        ctx = context
        if a.mode == "query_aware":
            ctx = context + qs[0]
            press.n_question = (len(pipe.tokenizer.encode(ctx, add_special_tokens=False))
                                - len(pipe.tokenizer.encode(context, add_special_tokens=False)))
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = pipe(ctx, questions=qs, answer_prefix=answer_prefix, press=press, max_new_tokens=a.max_new_tokens,
                   max_context_length=a.max_context + 4096, enable_thinking=False)
        dt = time.time() - t0
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device == "cuda" else None
        for i, (t, pred) in enumerate(zip(turns, out["answers"])):
            gold = gold_list(t["answer"])
            # Substring hit: SCBench's metric for the retrieval tasks (kv, prefix_suffix, vt, repoqa).
            # Other tasks need SCBench's own scorer, run on the saved predictions.
            hit = any(g.strip().lower() in pred.lower() for g in gold)
            rec = {"task": a.task, "id": row["id"], "turn": i, "press": a.press, "ratio": a.ratio,
                   "mode": a.mode, "ctx_tokens": ctx_tokens,
                   "crop": how, "depth": depth,
                   "pred": pred, "gold": gold, "hit": hit, "row_s": round(dt, 1),
                   "peak_gib": peak}
            f.write(json.dumps(rec) + "\n")
            print(f"id={row['id']} depth={depth} turn={i} hit={hit} pred={pred[:80]!r}")

print(f"\n{len(rows)} rows in {time.time() - t_all:.0f}s -> {a.out}")
