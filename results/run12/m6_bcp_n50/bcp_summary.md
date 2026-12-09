# M6b: BrowseComp-Plus feasibility run (Qwen3-8B, thinking off, BM25, full cache on vLLM)

50 of the 830 queries (evenly spaced, the same ids every run would use). Each search returns the top 5 BM25 hits from
the 100,195-document corpus, each cut to its first 512 tokens; up to 32 searches per question; greedy decoding,
thinking off. Answers are graded by Qwen3-32B-AWQ with the BrowseComp grader prompt (`m6_bcp_judge.py`). Job 67175
(2026-12-09): 13.8 min on one A100 40GB, including vLLM startup and the judge.

| run | queries | accuracy | completed | overflow / error / max_calls | evidence recall | recall@1 searches | recall@2 searches | recall@4 searches | recall@8 searches | recall@16 searches | recall@32 searches | searches | mean / max prompt | s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bcp__vllm_auto__n50 | 50 | 0.020 (1) | 0.98 | 1 / 0 / 0 | 0.016 | 0.005 | 0.016 | 0.016 | 0.016 | 0.016 | 0.016 | 1.8 | 5783 / 39027 | 12 |

Accuracy counts every question that did not finish (overflow, error, max_calls) as wrong. Evidence recall = share of
each question's evidence documents that appeared in any search result.

**Searches per question:** 0 searches: 10 questions, 1: 29, 2: 3, 3: 3, 4: 1, 9: 2, 10: 1, 14: 1. The model writes
long descriptive searches (it restates the question's clues), not keywords, and then answers.

**Harness checks:** no malformed tool calls; 49 of 50 answers in the required `Exact Answer:` format (the 50th ran
past the 40,960-token context); tool messages hold the search results as intended.

**Retriever check** (CPU, `m6_bcp_prep.py` index): all 5,064 evidence docids of the 830 queries are in the index.
With the whole question as a single search, the index finds 1.5% / 4.7% / 11.5% of the evidence documents in its top
5 / 100 / 1000 (the 50 run queries), in line with the benchmark paper's BM25 baseline.

**Comparison:** the BrowseComp-Plus paper reports Qwen3-32B with BM25 at 3.5% accuracy and under one search per
question; IntentKV (arXiv 2606.09916) reports 15% for Qwen3-8B with thinking on and a dense retriever.

The per-question files (`runs/*.json`, `judge.jsonl`) are not committed: they hold the decrypted questions and
answers, which the benchmark asks never to appear as plain text online.
