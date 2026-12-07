# M6: KV compression on BFCL multi-turn (Qwen3-8B, thinking off, greedy)

multi_turn_long_context, 200 tasks. Accuracy = BFCL multi-turn accuracy (all turns correct). b / c = tasks only the full cache / only this run solves; p = exact McNemar test against the full-cache kvpress run. kept = cache slots / tokens seen; freed = share of 16-token blocks with no kept token (what a paged server could reuse). sessions/A100 = sessions that fit in one A100's KV pool (137,264 tokens in BF16, 2x in FP8) with each at its peak; the system prompt (tool definitions) is held once for all sessions, as prefix caching does; the full cache and the vLLM runs get the same sharing (full cache with nothing shared: 11.5).

| method | compression | accuracy | Δ vs full | b / c | p | after turn 0 | kept | freed | sessions/A100 | s/task |
|---|---|---|---|---|---|---|---|---|---|---|
| Full cache | 1x | 0.165 ± 0.026 |  |  |  | 0.49 | 1.00 | 0.00 | 20.2 | 36 |
| Full cache + FP8 E4M3 (simulated) | 1x | 0.170 ± 0.027 | +0.005 | 5 / 6 | 1 | 0.50 | 1.00 | 0.00 | 41.3 | 39 |
| SnapKV | 2x | 0.165 ± 0.026 | +0.000 | 0 / 0 | 1 | 0.48 | 0.98 | 0.00 | 20.3 | 35 |
| SnapKV | 4x | 0.165 ± 0.026 | +0.000 | 1 / 1 | 1 | 0.49 | 0.96 | 0.00 | 20.3 | 36 |
| SnapKV | 8x | 0.160 ± 0.026 | -0.005 | 2 / 1 | 1 | 0.49 | 0.95 | 0.00 | 20.5 | 35 |
| StreamingLLM | 2x | 0.145 ± 0.025 | -0.020 | 4 / 0 | 0.125 | 0.47 | 0.98 | 0.02 | 26.6 | 33 |
| StreamingLLM | 4x | 0.145 ± 0.025 | -0.020 | 4 / 0 | 0.125 | 0.47 | 0.96 | 0.04 | 34.4 | 34 |
| StreamingLLM | 8x | 0.145 ± 0.025 | -0.020 | 4 / 0 | 0.125 | 0.48 | 0.95 | 0.05 | 42.6 | 34 |
| StreamingLLM | 16x | 0.140 ± 0.025 | -0.025 | 5 / 0 | 0.0625 | 0.47 | 0.91 | 0.09 | 61.2 | 30 |
| StreamingLLM | 24x | 0.095 ± 0.021 | -0.070 | 14 / 0 | 0.000122 | 0.47 | 0.88 | 0.12 | 81.2 | 29 |
| Turn-aware (M5) | 2x | 0.150 ± 0.025 | -0.015 | 4 / 1 | 0.375 | 0.48 | 0.98 | 0.02 | 26.6 | 34 |
| Turn-aware (M5) | 4x | 0.150 ± 0.025 | -0.015 | 4 / 1 | 0.375 | 0.47 | 0.96 | 0.04 | 34.5 | 35 |
| Turn-aware (M5) | 8x | 0.150 ± 0.025 | -0.015 | 3 / 0 | 0.25 | 0.47 | 0.95 | 0.05 | 42.7 | 33 |
| Turn-aware (M5) | 16x | 0.150 ± 0.025 | -0.015 | 4 / 1 | 0.375 | 0.48 | 0.91 | 0.09 | 62.0 | 29 |
| Turn-aware (M5) | 24x | 0.150 ± 0.025 | -0.015 | 4 / 1 | 0.375 | 0.48 | 0.87 | 0.13 | 83.2 | 29 |
| Turn-aware (M5) + FP8 E4M3 (simulated) | 16x | 0.145 ± 0.025 | -0.020 | 8 / 4 | 0.388 | 0.48 | 0.90 | 0.10 | 127.2 | 30 |
| vLLM BF16, full cache | 1x | 0.185 ± 0.027 | +0.020 | 0 / 4 | 0.125 | 0.49 | 1.00 | 0.00 | 20.2 | 24 |
| vLLM FP8 E4M3, full cache | 1x | 0.160 ± 0.026 | -0.005 | 5 / 4 | 1 | 0.51 | 1.00 | 0.00 | 41.3 | 23 |

## Fraction of tasks still correct after each turn

| method | compression | turn 0 | turn 1 | turn 2 | turn 3 | turn 4 | turn 5 | turn 6 |
|---|---|---|---|---|---|---|---|---|
| Full cache | 1x | 0.49 | 0.29 | 0.22 | 0.19 | 0.17 | 0.17 | 0.17 |
| Full cache + FP8 E4M3 (simulated) | 1x | 0.50 | 0.30 | 0.23 | 0.20 | 0.17 | 0.17 | 0.17 |
| SnapKV | 2x | 0.48 | 0.29 | 0.22 | 0.19 | 0.17 | 0.17 | 0.17 |
| SnapKV | 4x | 0.49 | 0.29 | 0.22 | 0.19 | 0.17 | 0.17 | 0.17 |
| SnapKV | 8x | 0.49 | 0.29 | 0.21 | 0.18 | 0.16 | 0.16 | 0.16 |
| StreamingLLM | 2x | 0.47 | 0.27 | 0.20 | 0.17 | 0.14 | 0.14 | 0.14 |
| StreamingLLM | 4x | 0.47 | 0.27 | 0.20 | 0.17 | 0.14 | 0.14 | 0.14 |
| StreamingLLM | 8x | 0.48 | 0.27 | 0.20 | 0.17 | 0.14 | 0.14 | 0.14 |
| StreamingLLM | 16x | 0.47 | 0.26 | 0.20 | 0.17 | 0.14 | 0.14 | 0.14 |
| StreamingLLM | 24x | 0.47 | 0.23 | 0.14 | 0.11 | 0.10 | 0.10 | 0.10 |
| Turn-aware (M5) | 2x | 0.48 | 0.27 | 0.20 | 0.17 | 0.15 | 0.15 | 0.15 |
| Turn-aware (M5) | 4x | 0.47 | 0.27 | 0.20 | 0.17 | 0.15 | 0.15 | 0.15 |
| Turn-aware (M5) | 8x | 0.47 | 0.27 | 0.20 | 0.17 | 0.15 | 0.15 | 0.15 |
| Turn-aware (M5) | 16x | 0.48 | 0.28 | 0.20 | 0.17 | 0.15 | 0.15 | 0.15 |
| Turn-aware (M5) | 24x | 0.48 | 0.28 | 0.20 | 0.17 | 0.15 | 0.15 | 0.15 |
| Turn-aware (M5) + FP8 E4M3 (simulated) | 16x | 0.48 | 0.28 | 0.20 | 0.17 | 0.14 | 0.14 | 0.14 |
| vLLM BF16, full cache | 1x | 0.49 | 0.29 | 0.24 | 0.21 | 0.18 | 0.18 | 0.18 |
| vLLM FP8 E4M3, full cache | 1x | 0.51 | 0.29 | 0.21 | 0.18 | 0.16 | 0.16 | 0.16 |

Inference errors (malformed tool calls, prompts over 40,960 tokens) count as failing at turn 0, since BFCL does not record their turn; final accuracy is unaffected.
