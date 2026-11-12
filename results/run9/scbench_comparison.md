# M3 vs. published SCBench (Li et al., ICLR 2025, arXiv 2412.10319v2)

Numbers from the paper were taken from the PDF text (Tables 2, 5, 9, 11, 12; Sec. 1 and 5). Paper scores are
percentages; ours are fractions (x100 to compare).

## Setups differ in three ways

| | SCBench | Ours (run 9) |
|---|---|---|
| Models | Llama-3.1-8B/70B, Qwen2.5-32B/72B, Llama-3-8B-262K, GLM-4-9B-1M (+ Mamba, Jamba) | Qwen2.5-7B-Instruct, Qwen3-8B (no overlap) |
| Context | Retr.KV 125K, Retr.PS 112K tokens on average (Table 2) | cropped to 32K, answers kept at their original depth |
| Rows / requests | 100 sessions x 5 (Table 2) | 50 rows x 5 |
| SnapKV budget | 4096 tokens kept, window 32, kernel 5, avgpool (Table 9): about 1/30 of the context | ratios 1.33x, 2x, 4x, 8x (kvpress 0.5.5, window 32) |
| Metric | "Accuracy" (Table 3) | substring hit; answer prefix "The word is: " on prefix_suffix |

## Full cache

| Retr.KV / Retr.PS | multi-turn (Table 11) | multi-request (Table 12) |
|---|---|---|
| Llama-3.1-8B | 80.8 / 42.8 | 56.2 / 16.8 |
| Qwen2.5-32B | 56.4 / 39.4 | 27.2 / 23.0 |
| Qwen2.5-72B | 40.8 / 62.2 | 37.8 / 45.2 |
| GLM-4-9B-1M | 49.0 / 39.2 | 50.6 / 44.6 |
| **Ours, Qwen2.5-7B (32K)** | | **86 / 82** |
| **Ours, Qwen3-8B (32K)** | | **100 / 34** |

Our full-cache scores are higher on kv because the context is a quarter as long. Qwen3's low prefix_suffix score
is a model failure, not a scoring artifact: it often makes up a word by joining the prefix and suffix.

## SnapKV

Paper, SnapKV at ~1/30, average over the 5 requests (multi-request, Table 12; multi-turn, Table 11, is the same):

| | Retr.KV | Retr.PS |
|---|---|---|
| all six Transformer models | 0.0-0.2 | 0.0-0.4 |

Ours, average over the 5 requests, at our strongest setting (8x) and at 4x:

| | kv 4x | kv 8x | prefix_suffix 4x | prefix_suffix 8x |
|---|---|---|---|---|
| Qwen2.5-7B, query-aware | 8.4 | 2.4 | 3.2 | 2.4 |
| Qwen2.5-7B, query-agnostic | 1.6 | 0.8 | 0.0 | 0.0 |
| Qwen3-8B, query-aware | 18.8 | 8.0 | 5.6 | 4.4 |
| Qwen3-8B, query-agnostic | 2.8 | 0.8 | 0.4 | 0.0 |

The remaining points above zero are request 1 under query-aware compression; requests 2-5 are 0-6 at 4x and 0-2
at 8x. At ~30x the paper is past where even request 1 survives.

## Findings, theirs vs. ours

| SCBench finding | Ours |
|---|---|
| "Sparse decoding methods (sub-O(n) memory) perform well on the first query but lose accuracy in subsequent requests." (Sec. 1) | **Reproduced**, both models, both tasks. At 2x, request 1 vs requests 2-5: 72 vs 13 (Qwen2.5 kv), 96 vs 31 (Qwen3 kv), 56 vs 3 (Qwen2.5 prefix_suffix). |
| "sub-O(n) memory methods experience a sharp performance drop at a 1/4 compression rate." (Sec. 1, Fig. 4, Llama-3.1-8B) | **Reproduced.** At 4x, requests 2-5 are at 0-6 on every model/task; the query-agnostic curve is already below 45 at 1.33x. |
| SnapKV near 0 on Retr.KV and Retr.PS (Tables 11, 12) | **Consistent**: our 8x is 0-2 on requests 2-5. Not a numeric reproduction: different models, context and budget. |
| SnapKV "struggled to maintain accuracy without the query" (Sec. 5, Table 5: Llama-3.1-8B, Retr.String 0.0 / 0.0 with / without query) | **Extends it.** At 1/32 their retrieval score is already 0 with the query, so Table 5 cannot show the gap. Our milder ratios do: at 2x, with the query 72 (Qwen2.5) and 96 (Qwen3) on kv, without it 7 and 11. |
| Retr.KV and Retr.PS "involve random and incompressible key-value pairs and strings, require models to fully utilize their context window" (Sec. 5) | Consistent: these are the tasks where query-agnostic SnapKV fails first. |

## What would make it a numeric reproduction

Run one of the paper's models and budgets: Llama-3.1-8B-Instruct, SnapKV with 4096 tokens kept, full-length
contexts (~120K), multi-request mode, then compare with Table 12 (Retr.KV 0.2, Retr.PS 0.4; full cache 56.2 / 16.8).
On one A100-40GB, 120K tokens of Llama-3.1-8B cache is about 15 GiB on top of 15 GiB of weights: tight, so it
needs a short test (prefill activations at 120K may not fit) before a full run.
