# M6: KV compression on BFCL multi-turn (Qwen3-8B, thinking off, greedy)

multi_turn_long_context, 50 tasks. Accuracy = BFCL multi-turn accuracy (all turns correct). b / c = tasks only the full cache / only this run solves; p = exact McNemar test against the full-cache kvpress run. kept = cache slots / tokens seen; freed = share of 16-token blocks with no kept token (what a paged server could reuse). sessions/A100 = sessions that fit in one A100's KV pool (137,264 tokens in BF16, 2x in FP8) with each at its peak; the system prompt (tool definitions) is held once for all sessions, as prefix caching does; the full cache and the vLLM runs get the same sharing (full cache with nothing shared: 11.0).

| method | compression | accuracy | Δ vs full | b / c | p | after turn 0 | kept | freed | sessions/A100 | s/task |
|---|---|---|---|---|---|---|---|---|---|---|
| Full cache | 1x | 0.160 ± 0.052 |  |  |  | 0.52 | 1.00 | 0.00 | 18.5 | 39 |
| SnapKV | 2x | 0.160 ± 0.052 | +0.000 | 0 / 0 | 1 | 0.50 | 0.98 | 0.00 | 18.5 | 40 |
| SnapKV | 8x | 0.180 ± 0.054 | +0.020 | 0 / 1 | 1 | 0.54 | 0.94 | 0.00 | 18.6 | 39 |
| StreamingLLM | 2x | 0.160 ± 0.052 | +0.000 | 0 / 0 | 1 | 0.52 | 0.97 | 0.03 | 25.2 | 38 |
| StreamingLLM | 4x | 0.160 ± 0.052 | +0.000 | 0 / 0 | 1 | 0.52 | 0.95 | 0.05 | 32.9 | 38 |
| StreamingLLM | 8x | 0.160 ± 0.052 | +0.000 | 0 / 0 | 1 | 0.56 | 0.94 | 0.06 | 40.5 | 39 |
| Turn-aware (M5) | 2x | 0.180 ± 0.054 | +0.020 | 0 / 1 | 1 | 0.52 | 0.97 | 0.03 | 25.2 | 42 |
| Turn-aware (M5) | 4x | 0.180 ± 0.054 | +0.020 | 0 / 1 | 1 | 0.52 | 0.95 | 0.05 | 32.9 | 40 |

## Fraction of tasks still correct after each turn

| method | compression | turn 0 | turn 1 | turn 2 | turn 3 | turn 4 | turn 5 |
|---|---|---|---|---|---|---|---|
| Full cache | 1x | 0.52 | 0.32 | 0.22 | 0.18 | 0.16 | 0.16 |
| SnapKV | 2x | 0.50 | 0.30 | 0.22 | 0.18 | 0.16 | 0.16 |
| SnapKV | 8x | 0.54 | 0.34 | 0.24 | 0.20 | 0.18 | 0.18 |
| StreamingLLM | 2x | 0.52 | 0.30 | 0.22 | 0.18 | 0.16 | 0.16 |
| StreamingLLM | 4x | 0.52 | 0.30 | 0.22 | 0.18 | 0.16 | 0.16 |
| StreamingLLM | 8x | 0.56 | 0.32 | 0.22 | 0.18 | 0.16 | 0.16 |
| Turn-aware (M5) | 2x | 0.52 | 0.30 | 0.22 | 0.20 | 0.18 | 0.18 |
| Turn-aware (M5) | 4x | 0.52 | 0.30 | 0.22 | 0.20 | 0.18 | 0.18 |

Inference errors (malformed tool calls, prompts over 40,960 tokens) count as failing at turn 0, since BFCL does not record their turn; final accuracy is unaffected.
