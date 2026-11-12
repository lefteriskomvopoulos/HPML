# M3: SnapKV on SCBench (kvpress 0.5.5, 50 rows, 32K context, 5 requests per row)

Accuracy (substring hit). Full = no compression; the full-cache column for the query-aware rows is the
same uncompressed run, split by request. +- one standard error.

## Qwen2.5-7B-Instruct, `scbench_kv`

| | full | 1.33x | 2x | 4x | 8x |
|---|---|---|---|---|---|
| Query-aware, request 1 | 0.86 ± 0.05 | 0.86 ± 0.05 | 0.72 ± 0.06 | 0.34 ± 0.07 | 0.10 ± 0.04 |
| Query-aware, requests 2-5 | 0.86 ± 0.02 | 0.47 ± 0.04 | 0.13 ± 0.02 | 0.02 ± 0.01 | 0.01 ± 0.00 |
| Query-agnostic, all requests | 0.86 ± 0.02 | 0.32 ± 0.03 | 0.07 ± 0.02 | 0.02 ± 0.01 | 0.01 ± 0.01 |

## Qwen2.5-7B-Instruct, `scbench_prefix_suffix`

| | full | 1.33x | 2x | 4x | 8x |
|---|---|---|---|---|---|
| Query-aware, request 1 | 0.80 ± 0.06 | 0.70 ± 0.06 | 0.56 ± 0.07 | 0.16 ± 0.05 | 0.12 ± 0.05 |
| Query-aware, requests 2-5 | 0.82 ± 0.03 | 0.21 ± 0.03 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Query-agnostic, all requests | 0.82 ± 0.02 | 0.26 ± 0.03 | 0.06 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Qwen3-8B, `scbench_kv`

| | full | 1.33x | 2x | 4x | 8x |
|---|---|---|---|---|---|
| Query-aware, request 1 | 1.00 ± 0.00 | 0.96 ± 0.03 | 0.96 ± 0.03 | 0.72 ± 0.06 | 0.32 ± 0.07 |
| Query-aware, requests 2-5 | 0.99 ± 0.00 | 0.68 ± 0.03 | 0.31 ± 0.03 | 0.06 ± 0.02 | 0.02 ± 0.01 |
| Query-agnostic, all requests | 1.00 ± 0.00 | 0.42 ± 0.03 | 0.11 ± 0.02 | 0.03 ± 0.01 | 0.01 ± 0.01 |

## Qwen3-8B, `scbench_prefix_suffix`

| | full | 1.33x | 2x | 4x | 8x |
|---|---|---|---|---|---|
| Query-aware, request 1 | 0.42 ± 0.07 | 0.44 ± 0.07 | 0.36 ± 0.07 | 0.28 ± 0.06 | 0.22 ± 0.06 |
| Query-aware, requests 2-5 | 0.32 ± 0.03 | 0.12 ± 0.02 | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Query-agnostic, all requests | 0.34 ± 0.03 | 0.15 ± 0.02 | 0.05 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
