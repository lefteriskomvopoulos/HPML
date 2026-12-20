<h1 align="center">KV Cache Management for Long-Context LLM Agents</h1>

<p align="center">
  <b>Eleftherios Komvopoulos</b> (ek4538) &nbsp;·&nbsp; <b>Shreyansh Saurabh</b> (ss21034)<br>
  ECE-GY 9143 High Performance Machine Learning, NYU Tandon, Fall 2026<br>
  <a href="report/HPML_Final_Report.pdf"><b>Final report</b></a> &nbsp;|&nbsp;
  <a href="report/HPML_midpoint_report.pdf">Midpoint report</a> &nbsp;|&nbsp;
  <a href="KV%20Cache%20Management%20for%20Long-Context%20LLM%20Agents.pdf">Proposal</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/model-Qwen3--8B-2563eb" alt="Qwen3-8B">
  <img src="https://img.shields.io/badge/GPU-1x%20A100%2040GB-3b424d" alt="A100 40GB">
  <img src="https://img.shields.io/badge/serving-vLLM%200.11-6a4ce2" alt="vLLM 0.11">
  <img src="https://img.shields.io/badge/eviction-kvpress%200.5.5-00b894" alt="kvpress 0.5.5">
  <img src="https://img.shields.io/badge/benchmark-BFCL%20v4-f47230" alt="BFCL v4">
</p>

## Problem statement

An LLM agent that uses tools keeps its whole conversation in GPU memory, in the KV cache: its instructions, the tool
definitions, and every request, tool call, tool output and reply. For Qwen3-8B each token costs 144 KiB, and agent
conversations get long because one tool output can be tens of thousands of tokens: in BFCL's long-context tasks a
conversation peaks at 11.7K tokens on average and up to 40.7K. On one A100 40GB the cache pool holds about 137K
tokens, so only about **11 such conversations fit at once**. Memory, not compute, limits how many agents a GPU can
serve.

**Our question:** how small can each conversation's KV cache get before the agent starts failing, and how many more
conversations then fit on one A100? We answer it under the rules of a real paged server: memory is freed in 16-token
blocks, the tool list shared by all conversations is stored once, and a task counts as solved only if every turn is
correct.

**Our approach:** store the cache in **FP8**, and **delete old history** under a memory cap per conversation, comparing
SnapKV, StreamingLLM and **M5**, our rule that deletes whole 16-token blocks, removes old tool outputs first and never
deletes the user's requests. Results are on 200 BFCL long-context tasks with Qwen3-8B, every turn checked.

<p align="center">
  <img src="assets/fig_capacity.png" width="70%" alt="Accuracy against conversations per A100">
</p>

| Configuration | BFCL accuracy | Conversations per A100 |
|---|:---:|:---:|
| Full cache, nothing shared | 16.5% | 11.5 |
| + tool list stored once | 16.5% | 20.2 |
| + FP8 cache | 17.0% | 41.3 |
| **M5, 24x cap** | **15.0%** | **83.2** |
| **M5, 16x cap + FP8** | **14.5%** | **127.2** |
| StreamingLLM, 24x cap (same memory as M5) | 9.5% | 81.2 |

**11x more conversations per A100, 2 points below the full cache.** At 24x, M5 solves 11 tasks StreamingLLM fails
and loses none (McNemar p ≈ 0.001).

## Contents

1. [Problem statement](#problem-statement)
2. [Method](#method)
3. [Results](#results)
4. [Observations](#observations)
5. [Milestones](#milestones)
6. [Repository](#repository)
7. [Reproduce](#reproduce)
8. [Limitations](#limitations)

## Method

<p align="center">
  <img src="assets/fig_pipeline.png" width="100%" alt="Evaluation pipeline">
</p>

- **Serving layer.** vLLM pages memory but cannot delete tokens mid-conversation; kvpress can, but runs on
  Transformers. So BFCL talks to our OpenAI-compatible server on Transformers + kvpress
  (`code/m6_kvpress_server.py`), which keeps one conversation's cache across steps. Capacity comes from its logs and
  vLLM's measured pool.
- **Tool list stored once** (prefix caching): never deleted, not counted against the cap.
- **FP8 cache:** E5M2 via our 3-line vLLM patch, E4M3 via FlashInfer 0.3.1; simulated (K and V rounded to E4M3)
  when combined with eviction.
- **Cap per conversation:** 20,480 down to 1,706 tokens (2x to 24x below the 40,960 context).
- **M5** (`code/m5_turn_aware.py`): deletes whole blocks by message type and age, the same blocks in every layer and
  head, so each deleted block is real memory. SnapKV deletes as many tokens but frees no block.

<p align="center">
  <img src="assets/fig_blocks.png" width="49%" alt="Token-level vs block-level deletion">
  <img src="assets/fig_m5_order.png" width="49%" alt="M5 deletion order">
</p>

<p align="center">
  <img src="assets/fig_lengths.png" width="55%" alt="Peak conversation length against the caps"><br>
  <sub>Most conversations pass the tight caps: 70% exceed the 24x cap.</sub>
</p>

## Results

<details>
<summary><b>Full results table</b> (McNemar against the full cache; freed = share of 16-token blocks reusable)</summary>

| Method | Cap | Accuracy | Lost / gained | p | Freed | Conv. / A100 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Full cache, nothing shared | | 16.5% | | | 0% | 11.5 |
| Full cache, tool list once | | 16.5% | | | 0% | 20.2 |
| Full cache + FP8 (simulated) | | 17.0% | 5 / 6 | 1.00 | 0% | 41.3 |
| vLLM, BF16 | | 18.5% | 0 / 4 | 0.13 | 0% | 20.2 |
| vLLM, FP8 E4M3 | | 16.0% | 5 / 4 | 1.00 | 0% | 41.3 |
| SnapKV | 2x to 8x | 16.0 to 16.5% | ≤ 2 / 1 | 1.00 | 0% | 20.3 to 20.5 |
| StreamingLLM | 2x to 16x | 14.0 to 14.5% | 4 to 5 / 0 | 0.06 to 0.13 | 2 to 9% | 26.6 to 61.2 |
| StreamingLLM | 24x | 9.5% | 14 / 0 | 0.0001 | 12% | 81.2 |
| M5 (ours) | 2x to 24x | 15.0% | 3 to 4 / 0 to 1 | 0.25 to 0.38 | 2 to 13% | 26.6 to 83.2 |
| M5 + FP8 (simulated) | 16x | 14.5% | 8 / 4 | 0.39 | 10% | 127.2 |

Source: `results/run11/m6_final_n200/m6_tables.md`.
</details>

**What gets deleted matters once memory is tight.** Up to 16x, M5 and StreamingLLM stay within 2 tasks. At 24x the
oldest history includes the user's requests: StreamingLLM drops them and fails, M5 keeps them. Half of all tasks fail
at turn 0 with every method, so the low baseline is not caused by compression.

<p align="center">
  <img src="assets/fig_turns.png" width="49%" alt="Tasks still correct after each turn">
  <img src="assets/fig_case142.png" width="49%" alt="Task 142 case study"><br>
  <sub>Left: tasks still correct after each turn at 24x. Right: task 142, where StreamingLLM forgets the stock the user named.</sub>
</p>

**FP8 doubles capacity, not speed.** The A100 has no FP8 math, so values are converted back to BF16: with 8 requests at
once the first token comes 3x sooner (fewer requests wait for memory) but each later token is about 2x slower. Accuracy shows
no significant change (vLLM 37 vs 32 of 200, p = 0.13).

<p align="center">
  <img src="assets/fig_fp8_load.png" width="49%" alt="BF16 vs FP8 under load">
  <img src="assets/fig_scbench.png" width="49%" alt="SnapKV on SCBench"><br>
  <sub>Left: BF16 vs FP8 E4M3 on vLLM + FlashInfer. Right: SnapKV on SCBench serves only the question it compressed for.</sub>
</p>

**BrowseComp-Plus** (feasibility only): with thinking off, Qwen3-8B solved 1 of 50 queries and averaged 5.8K-token
prompts, too few correct answers and too short to test compression (`results/run12/`).

### Earlier milestones

**M1 and M2** (vLLM 0.11.0 on Triton for both cache types, so the cache format is the only difference): the weights
take 15.27 GiB, leaving 18.81 GiB for the KV cache at `gpu_memory_utilization=0.90`. BF16 holds 136,928 tokens
(4.18 sessions of 32K), matching 2 (K, V) × 36 layers × 8 KV heads × 128 dims × 2 B = 144 KiB per token; FP8 E5M2
holds 273,904 (8.36). Under load, preemptions are 0/0/14/30 (BF16) and 0/0/0/13 (FP8) at concurrency 2/4/8/16.
BFCL multi-turn base: 49.5% (BF16) vs 47.0% (E5M2), p ≈ 0.55. Prompts stay under 20K tokens, so this category never
fills the cache.

**M3: SnapKV on SCBench** (kvpress 0.5.5, contexts cropped to 32K, 50 rows per task). The shared context is
compressed once, then answers 5 requests. At 2x:

| | full cache | query-aware, request 1 | query-aware, requests 2-5 | query-agnostic |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct, `kv` | 0.86 | 0.72 | 0.13 | 0.07 |
| Qwen2.5-7B-Instruct, `prefix_suffix` | 0.82 | 0.56 | 0.03 | 0.06 |
| Qwen3-8B, `kv` | 1.00 | 0.96 | 0.31 | 0.11 |
| Qwen3-8B, `prefix_suffix` | 0.34 | 0.36 | 0.04 | 0.05 |

A query-aware cache serves only the question it was compressed for; later requests fall to about the query-agnostic
level. This reproduces SCBench's finding qualitatively (`results/run9/scbench_comparison.md`, `m3_scbench.png`).

## Observations

1. **Only deleting whole blocks saves memory.** SnapKV deletes as many tokens as the others but frees no 16-token
   block, so it stays at 20 conversations per A100.
2. **The cap must be per conversation, with the tool list and requests protected.** Our first M5 version cut the
   whole history by one ratio and solved 0 of 5 probe tasks.
3. **What is deleted matters once memory is tight.** Up to 16x, M5 and StreamingLLM stay within 2 tasks; at 24x
   StreamingLLM loses 14 tasks against the full cache, while M5 stays 3 below it at every cap.
4. **The low baseline is not caused by compression.** Half the tasks fail at turn 0 with every method, the full
   cache included.
5. **FP8 doubles capacity, not speed.** Accuracy shows no significant change, but on the A100 each later token is
   about 2x slower under load and total throughput stays flat.
6. **Combined:** tool list stored once, M5 and FP8 serve 127 conversations per A100 instead of 11.5, 2 points below
   the full cache.
7. **Eviction also speeds up our server:** 36 s per task with the full cache, 29 to 30 s at 16x and 24x.

## Milestones

| | Milestone | Status | Results |
|---|---|---|---|
| M0 | Environment: vLLM 0.11.0 and Qwen3-8B on NYU HPC Cloud Bursting A100s | Done | `results/run1/` |
| M1 | KV capacity and serving under load, BF16 vs FP8 | Done (FP8 = E5M2, after our vLLM patch) | `run2/`, `run5/` |
| M2 | BFCL multi-turn base, 200 tasks, BF16 vs FP8 | Done | `run7/` |
| M3 | SnapKV on SCBench (kvpress), checked against the paper | Done | `run9/` |
| M4 | FP8 E4M3 on the A100 through FlashInfer: capacity, speed, BFCL accuracy | Done; calibrated scales not done (vLLM 0.11 crashes with `--calculate-kv-scales`) | `run10/`, `run11/` |
| M5 | Our turn-aware block eviction (`code/m5_turn_aware.py`) | Done | used in M6 |
| M6 | Compression sweep on BFCL long-context, 200 tasks: SnapKV, StreamingLLM and M5 at 2x to 24x caps per conversation; FP8 + M5 (simulated) | Done | `run10/`, `run11/` |
| M6b | BrowseComp-Plus with the same methods | Feasibility run only (50 queries, full cache): 1 of 50 solved, 1.8 searches per question, so the compression runs were not done | `run12/` |
| Demo | Side-by-side replay of a logged task, StreamingLLM vs M5 (`code/m6_demo_replay.py`) | Done | reads `run11/` |

## Repository

```
├── assets/                 figures used in this README
├── report/                 final and midpoint reports
├── code/
│   ├── setup_*.sh          environments: vLLM, FlashInfer, kvpress, BFCL, BrowseComp-Plus
│   ├── patch_vllm_fp8_e5m2.sh
│   ├── m1_*, m2_*          capacity, load test, BFCL on vLLM
│   ├── m3_*                SnapKV on SCBench
│   ├── m5_turn_aware.py    M5 eviction
│   ├── m6_kvpress_server.py, m6_bfcl.sbatch, m6_report.py   compression sweep and tables
│   ├── m6_demo_replay.py   side-by-side replay of a logged task (no GPU)
│   └── m6_bcp_*            BrowseComp-Plus agent and judge
└── results/run*/           logs and outputs per milestone; final tables in run11/m6_final_n200/
```

## Reproduce

Everything runs on NYU HPC Cloud Bursting (account `ece_gy_9143_b-2026fa`, partition `c12m85-a100-1`). Copy the
files of `code/` to `~/HPML-Project`, then:

```bash
# One-time setup
cd ~/HPML-Project && mkdir -p logs results && unset SLURM_GET_USER_ENV
sbatch setup_kvpress_env.sbatch          # kvpress env and models (a job; wait for it to finish)
bash setup_bfcl_env.sh                   # BFCL evaluator in ~/envs/bfcl

# BFCL long-context, 200 tasks
LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch none 0                  # full cache
for P in snapkv streaming_llm turn_aware; do for B in b20480 b10240 b5120; do
  LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch $P $B; done; done     # 2x, 4x, 8x
for P in streaming_llm turn_aware; do for B in b2560 b1706; do
  LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch $P $B; done; done     # 16x, 24x
python m6_report.py results/m6/*__n200 --out results/m6_final_n200      # tables and figures
```

<details>
<summary><b>More commands and cluster notes</b></summary>

```bash
# M0-M2: environment, capacity, load, BFCL base
jid=$(sbatch --parsable setup_vllm_env.sbatch) && sbatch --dependency=afterok:$jid m1_capacity.sbatch
bash patch_vllm_fp8_e5m2.sh && export VLLM_ATTENTION_BACKEND=TRITON_ATTN
sbatch m1_load.sbatch auto && sbatch m1_load.sbatch fp8_e5m2
bash setup_bfcl_env.sh && sbatch m2_bfcl.sbatch auto && sbatch m2_bfcl.sbatch fp8_e5m2

# M3: SnapKV on SCBench
jid=$(sbatch --parsable setup_kvpress_env.sbatch)
sbatch --time=02:00:00 m3_scbench.sbatch Qwen/Qwen3-8B scbench_kv query_aware "0.25 0.5 0.75 0.875"
python m3_report.py results/m3 .

# M4: FP8 E4M3 through FlashInfer
bash setup_flashinfer_env.sh
for KV in auto fp8; do VENV=/scratch/$USER/envs/vllm_fi VLLM_ATTENTION_BACKEND=FLASHINFER SUFFIX=_fi \
  sbatch --time=01:30:00 m1_load.sbatch $KV; done

# M6 extras: simulated FP8, vLLM anchor
FP8=1 LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch turn_aware b2560
for KV in auto fp8; do VENV=/scratch/$USER/envs/vllm_fi VLLM_ATTENTION_BACKEND=FLASHINFER SUFFIX=_fi \
  LIMIT=200 sbatch m6_vllm.sbatch $KV; done

# M6b: BrowseComp-Plus
sbatch --gres=gpu:1 --mem=64GB --time=01:30:00 --wrap "bash setup_bcp_env.sh"
LIMIT=50 sbatch m6_bcp.sbatch vllm
```

- Use Cloud Bursting, not Torch (the course account is rejected there).
- Run `unset SLURM_GET_USER_ENV` before `sbatch` from a Jupyter terminal, or jobs are held.
- Install inside a job: the login node kills pip, and its Python 3.9 cannot run vLLM 0.11.
- Cloud A100s sometimes fail to boot; every M6 job resumes when resubmitted.
- Keep numpy at 1.26.4 in the BFCL env.

</details>

**Demo** (local, no GPU): task 142 at 24x, StreamingLLM vs M5, one turn per Enter.

```bash
cd code && python3 m6_demo_replay.py \
  ../results/run11/m6/multi_turn_long_context__streaming_llm__b1706__n200 \
  ../results/run11/m6/multi_turn_long_context__turn_aware__b1706__n200 \
  --task multi_turn_long_context_142 --turns 2,3 --step --pace 0.3
```

## Limitations

One model and one main benchmark with a low baseline; eviction capacity is computed from logs rather than measured
in one engine; FP8 with M5 is simulated and FP8 scales are uncalibrated; each configuration ran once. Next: M5
inside vLLM's block manager, calibrated FP8, and BrowseComp-Plus with thinking on.

---

Built on [vLLM](https://github.com/vllm-project/vllm), [kvpress](https://github.com/NVIDIA/kvpress),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard),
[SCBench](https://github.com/microsoft/MInference/tree/main/scbench) and
[BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus). Full references are in the
[final report](report/HPML_Final_Report.pdf).
