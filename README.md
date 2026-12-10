# KV Cache Management for Long-Context LLM Agents

ECE-GY 9143 High Performance Machine Learning, Fall 2026
Shreyansh Saurabh (ss21034) and Eleftherios Komvopoulos (ek4538)

## 1. Project description

A tool-using LLM agent keeps its whole conversation in the KV cache: instructions, tool definitions, every request,
tool output and reply. On one A100 40GB, Qwen3-8B's weights take 15.3 GiB and the KV pool holds about 137K tokens,
so only about 11 long agent conversations fit at once. We asked how small that memory can get before the agent
starts failing, and how many more conversations one A100 can then serve.

We tested two levers:

- **Fewer bits:** an FP8 KV cache. vLLM 0.11 has no FP8 path on the A100, so we first patched it for E5M2, then
  got E4M3 working through FlashInfer.
- **Deleting history (eviction)** under a fixed memory cap per conversation: SnapKV, StreamingLLM, and our
  **M5**, a turn-aware rule that deletes whole 16-token blocks, oldest tool output first, and keeps the user's
  requests.

The main accuracy numbers come from BFCL v4 multi-turn (200 long-context agent tasks, every turn checked) with Qwen3-8B,
thinking off and greedy decoding. Capacity is reported as conversations (sessions) per A100.

**Headline.** Storing the shared tool list once takes the full cache from 11 to 20 conversations per A100 at 16.5%
accuracy. M5 at a 24x cap reaches 83 conversations at 15.0% (3 tasks fewer, not significant), and M5 with FP8
reaches 127 at 14.5%. StreamingLLM uses the same memory as M5 but falls to 9.5% at 24x; there M5 wins 11 tasks and
loses none (McNemar p ≈ 0.001).

Full plan: `KV Cache Management for Long-Context LLM Agents.pdf`. Midpoint report: `report/HPML_midpoint_report.pdf`.

## 2. Milestones and status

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

Changes from the proposal:

- BFCL: 200 long-context tasks for the compression sweep plus 200 base tasks in M2, instead of 400 base tasks. The
  base category never fills the cache (M2), so it cannot test compression.
- Capacity for eviction is computed from each conversation's peak memory in our logs, not read from vLLM. kvpress
  (which can evict mid-conversation) runs on plain Transformers, and vLLM (paged serving) cannot evict
  mid-conversation, so no single engine runs both.
- FP8 combined with M5 is simulated on our server: every stored key and value is rounded to FP8 E4M3 and kept in
  BF16. The accuracy is exact; memory uses the 2x pool measured in vLLM.
- We did not compare against IntentKV or CommitKV numbers.

## 3. Repository and code structure

```
KV Cache Management for Long-Context LLM Agents.pdf    the proposal
report/                         midpoint report (PDF and Word)
code/
  setup_vllm_env.sh / .sbatch   one-time setup, run as a job: Python 3.12 venv + vLLM 0.11.0 + Qwen3-8B
  patch_vllm_fp8_e5m2.sh        3-line fix to vLLM 0.11's Triton path so fp8_e5m2 works on sm80 (keeps .orig backups)
  setup_flashinfer_env.sh       M4: a separate vLLM env with FlashInfer 0.3.1 and NVIDIA's CUDA 12.8.1 nvcc, for E4M3
  m1_capacity.py / .sbatch      KV pool size and max 32K sessions per cache dtype, plus greedy answers to compare
  m1_load.sbatch KV             vllm serve + vllm bench serve at concurrency 2/4/8/16, plus /metrics counters
  setup_bfcl_env.sh             BFCL evaluator in its own venv (~/envs/bfcl), with an import check
  m2_bfcl.sbatch KV [CAT]       vllm serve + bfcl generate/evaluate for one cache type, plus /metrics counters
  setup_kvpress_env.sh / .sbatch  kvpress 0.5.5 env (~/envs/kvpress), models and SCBench, run as a job
  m3_scbench_snapkv.py          SnapKV on one SCBench task: compress the shared context once, answer every request
  m3_scbench.sbatch M T MODE R  one model/task/mode over eviction ratios R (0 = full cache); resumes by resubmitting
  m3_summarize.py               accuracy per request index for each M3 output file
  m3_report.py DIR [OUT]        M3 tables (m3_tables.md) and figure (m3_scbench.png)
  m5_turn_aware.py              M5: turn-aware block eviction, loaded by the server with --press turn_aware
  m6_kvpress_server.py          OpenAI-compatible /v1/completions on Transformers + kvpress. Keeps one conversation's
                                compressed cache across BFCL steps. --press none/snapkv/streaming_llm/turn_aware,
                                --budget N (cap per conversation, tool list shared and protected), --fp8-cache
  m6_bfcl.sbatch PRESS RATIO    the server + bfcl generate/evaluate on a fixed task subset (LIMIT, default 50);
                                RATIO "bN" = budget mode with N tokens per conversation; FP8=1 adds --fp8-cache
  m6_vllm.sbatch [KV]           the same tasks on vllm serve (full cache, BF16 or FP8) through m6_vllm_proxy.py
  m6_vllm_proxy.py              thinking-off proxy in front of vllm serve (same think block, 40,960 limit, max-gen)
  m6_turns.py ROOT...           accuracy after each turn (from BFCL's score file) + cache size from the server log
  m6_report.py ROOT...          M6 tables (McNemar vs full cache, conversations per A100) and figures
  m6_demo_replay.py LEFT RIGHT  demo: one task from two saved runs, side by side, turn by turn (no GPU, no model)
  setup_bcp_env.sh              BrowseComp-Plus, one time (64 GB job): ~/envs/bcp, decrypted queries, BM25 index,
                                judge weights
  m6_bcp_prep.py                decrypts the queries (read directly from parquet), builds the BM25 index (Lucene formula, k1 0.9, b 0.4)
  m6_bcp_agent.py               search agent over /v1/completions (top-5 hits x 512 tokens, up to 32 searches, greedy)
  m6_bcp_judge.py RUN...        Qwen3-32B-AWQ judge + summary (accuracy, completion, evidence recall after k searches)
  m6_bcp.sbatch PRESS [RATIO]   agent on vllm (PRESS=vllm) or the kvpress server (ratio, or b<tokens> budget and
                                FP8=1 as in m6_bfcl.sbatch), then the judge, in one job
results/
  run1/    Python 3.9 crash (jobs 26360, 26363), then the first capacity run (jobs 26378, 26379)
  run2/    BF16 capacity and load on Triton (jobs 26394-26396); E5M2 crash logs
  run5/    FP8-E5M2 capacity and load with the patch (runs 3-4 were failed patch attempts)
  run6/    BFCL crash at import: qwen_agent needs soundfile (jobs 27118, 27119)
  run7/    BFCL multi_turn_base, BF16 vs FP8-E5M2 (jobs 27265, 27266)
  run9/    M3 SnapKV on SCBench: tables, figure and paper comparison (scbench_comparison.md)
  run10/   M4 E4M3 capacity (job 61427); M6 at 200 tasks: full cache, SnapKV / StreamingLLM / M5 at 2x/4x/8x,
           StreamingLLM and M5 at 16x, vLLM BF16 and E4M3 (jobs 61898-61909, 62000-62001).
           m6_budget_n50/ = tables of the 50-task sweep; m6_budget_n200/ = tables at that point, with
           m5_wins_vs_streaming.txt (their figures are superseded by run11/m6_final_n200/)
  run11/   24x cap for StreamingLLM and M5, simulated FP8 for the full cache and M5 at 16x (jobs 63300-63303),
           E4M3 vs BF16 speed test on FlashInfer (m1_load_*_fi*, jobs 62927, 62928).
           m6_final_n200/ = the final tables and figures over all 200-task runs
  run12/   M6b BrowseComp-Plus feasibility run, full cache, 50 questions (job 67175): m6_bcp_n50/bcp_summary.md
```

Each BFCL run folder is named `<category>__<press>__<cap>__n<tasks>` (cap `b1706` = 1,706 tokens per conversation,
`r0` = no cap) and holds BFCL's `result/` and `score/` files plus our server's request log.

## 4. Example commands

Everything runs on NYU HPC **Cloud Bursting** (Open OnDemand shell), account `ece_gy_9143_b-2026fa`, partition
`c12m85-a100-1`. Put the files of `code/` in `~/HPML-Project`, then:

```
cd ~/HPML-Project && mkdir -p logs results && unset SLURM_GET_USER_ENV

# M0-M2: environment, capacity, load, BFCL base
jid=$(sbatch --parsable setup_vllm_env.sbatch) && sbatch --dependency=afterok:$jid m1_capacity.sbatch
bash patch_vllm_fp8_e5m2.sh      # once after setup; re-running setup_vllm_env.sh wipes the venv, so re-patch after it
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
sbatch m1_load.sbatch auto && sbatch m1_load.sbatch fp8_e5m2
bash setup_bfcl_env.sh && sbatch m2_bfcl.sbatch auto && sbatch m2_bfcl.sbatch fp8_e5m2   # about 35 min each

# M3: SnapKV on SCBench (one model/task/mode per job; resubmit the same line to resume)
jid=$(sbatch --parsable setup_kvpress_env.sbatch)
sbatch --time=02:00:00 m3_scbench.sbatch Qwen/Qwen3-8B scbench_kv query_agnostic "0 0.25 0.5 0.75 0.875"
sbatch --time=02:00:00 m3_scbench.sbatch Qwen/Qwen3-8B scbench_kv query_aware    "0.25 0.5 0.75 0.875"
python m3_report.py results/m3 .                           # tables + figure (needs matplotlib)

# M4: FP8 E4M3 through FlashInfer (one-time env on /scratch, CPU only), then capacity and load for both cache types
bash setup_flashinfer_env.sh
VENV=/scratch/$USER/envs/vllm_fi VLLM_ATTENTION_BACKEND=FLASHINFER KV_LIST="auto fp8" \
  sbatch --time=01:00:00 m1_capacity.sbatch
for KV in auto fp8; do VENV=/scratch/$USER/envs/vllm_fi VLLM_ATTENTION_BACKEND=FLASHINFER SUFFIX=_fi \
  sbatch --time=01:30:00 m1_load.sbatch $KV; done

# M6: BFCL long-context, 200 tasks; "bN" = cap of N tokens per conversation (b20480 ... b1706 = 2x ... 24x).
# Copy m5_turn_aware.py and m6_*.py next to the sbatch files. A job that hits its time limit resumes when resubmitted.
LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch none 0                         # full cache: the baseline
for P in snapkv streaming_llm turn_aware; do for B in b20480 b10240 b5120; do
  LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch $P $B; done; done
for P in streaming_llm turn_aware; do for B in b2560 b1706; do               # 16x and 24x
  LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch $P $B; done; done
FP8=1 LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch none 0                   # simulated FP8, full cache
FP8=1 LIMIT=200 sbatch --time=03:00:00 m6_bfcl.sbatch turn_aware b2560         # simulated FP8 + M5 at 16x
for KV in auto fp8; do VENV=/scratch/$USER/envs/vllm_fi VLLM_ATTENTION_BACKEND=FLASHINFER SUFFIX=_fi \
  LIMIT=200 sbatch m6_vllm.sbatch $KV; done                                    # vLLM anchor: BF16 and E4M3
~/envs/bfcl/bin/python m6_turns.py results/m6/*/                              # quick turn-by-turn check
python m6_report.py results/m6/*__n200 --out results/m6_final_n200             # tables + figures (needs matplotlib)

# M6b BrowseComp-Plus: setup once as a 64 GB job, then the full-cache check (run), then the budget runs (not run, see 5)
sbatch --gres=gpu:1 --mem=64GB --time=01:30:00 --output=logs/setup_bcp_%j.txt --wrap "bash setup_bcp_env.sh"
LIMIT=50 sbatch m6_bcp.sbatch vllm                          # 50 of the 830 queries on vLLM + Qwen3-32B judge
LIMIT=50 sbatch --time=04:00:00 m6_bcp.sbatch none 0        # full cache on the kvpress server
for p in turn_aware streaming_llm; do for b in b10240 b2560; do
  LIMIT=50 sbatch --time=04:00:00 m6_bcp.sbatch $p $b; done; done   # 4x / 16x budgets, as on BFCL
```

The demo runs locally on the saved results, with plain Python 3.9+ and no GPU. It shows task 142 at the 24x cap,
StreamingLLM on the left and M5 on the right; press Enter for the next turn:

```
cd code
python3 m6_demo_replay.py ../results/run11/m6/multi_turn_long_context__streaming_llm__b1706__n200 \
                          ../results/run11/m6/multi_turn_long_context__turn_aware__b1706__n200 \
                          --task multi_turn_long_context_142 --turns 2,3 --step --pace 0.3
```

Before each new set of runs, archive the previous one:
`mkdir -p runs/runN && mv logs results runs/runN/ && mkdir -p logs results`.

Cluster notes (problems we hit):

- **Use Cloud Bursting, not Torch.** From `torch-login` the course account is rejected with "Invalid Slurm account".
- **Submitting from a Jupyter terminal:** run `unset SLURM_GET_USER_ENV` before `sbatch`, or the job is held with
  `user_env_retrieval_failed_requeued_held`.
- **Install in a job, not on the login node.** The login node killed pip/uv three times. Cloud Bursting's `python` is
  3.9, which vLLM 0.11 cannot import, so `setup_vllm_env.sh` has uv fetch Python 3.12.
- **Cloud A100s sometimes fail to boot** (the job is requeued after about 10 minutes). Every M6 job resumes where it
  stopped, and generation stops 10 minutes before the time limit so the score is still written.
- **Keep numpy at 1.26.4 in ~/envs/bfcl.** Installing matplotlib there upgraded numpy and broke BFCL.
- **Storage:** venvs in `~/envs/`, the FlashInfer env and the model cache in `/scratch/$USER/`. Setup is one-time per user.

## 5. Results and observations

### Main result: accuracy against conversations per A100

BFCL multi-turn long-context, 200 tasks, accuracy = all turns correct. Lost / gained = tasks only the full cache /
only this run solves, p = exact McNemar test against the full cache on our server. Full table:
`results/run11/m6_final_n200/m6_tables.md`.

| Method | Cap | Accuracy | Lost / gained | p | Conversations per A100 |
|---|---|---|---|---|---|
| Full cache, nothing shared | none | 16.5% | | | 11.5 |
| Full cache, tool list stored once | none | 16.5% | | | 20.2 |
| Full cache + FP8 E4M3 (simulated) | none | 17.0% | 5 / 6 | 1 | 41.3 |
| vLLM, BF16 cache | none | 18.5% | 0 / 4 | 0.125 | 20.2 |
| vLLM, FP8 E4M3 cache | none | 16.0% | 5 / 4 | 1 | 41.3 |
| SnapKV | 2x / 4x / 8x | 16.5 / 16.5 / 16.0% | at most 2 / 1 | 1 | 20.3 to 20.5 |
| StreamingLLM | 2x / 4x / 8x / 16x | 14.5 / 14.5 / 14.5 / 14.0% | 4-5 / 0 | 0.06 to 0.125 | 26.6 / 34.4 / 42.6 / 61.2 |
| StreamingLLM | 24x | **9.5%** | 14 / 0 | 0.0001 | 81.2 |
| **M5 (ours)** | 2x / 4x / 8x / 16x / 24x | 15.0% at every cap | 3-4 / 0-1 | 0.25 to 0.375 | 26.6 / 34.5 / 42.7 / 62.0 / **83.2** |
| **M5 + FP8 E4M3 (simulated)** | 16x | 14.5% | 8 / 4 | 0.39 | **127.2** |

Conversations per A100 = (KV pool − tool list stored once) / mean peak tokens per conversation; the BF16 pool is
137,264 tokens and FP8 doubles it. The caps are 20,480 / 10,240 / 5,120 / 2,560 / 1,706 tokens per conversation,
2x to 24x below the 40,960-token maximum.

![Accuracy against conversations per A100](results/run11/m6_final_n200/m6_capacity.png)

### M5 against StreamingLLM, task by task

Both use the same memory at each cap, so only accuracy separates them. At these caps M5 never failed a task that
StreamingLLM solved.

| Cap | StreamingLLM solved | M5 solved | Only StreamingLLM | Only M5 |
|---|---|---|---|---|
| 8x | 29 / 200 | 30 / 200 | 0 | 1 |
| 16x | 28 / 200 | 30 / 200 | 0 | 2 |
| 24x | 19 / 200 | 30 / 200 | 0 | 11 (p ≈ 0.001) |

![Share of tasks still correct after each turn](results/run11/m6_final_n200/m6_turns.png)

In 10 of the 11 tasks won at 24x, StreamingLLM lost a detail from an earlier turn, such as the access token for a
booking (8 travel tasks, where it made one up) or the stock the user had named ("that stock"). In task 142 at 24x
the user names ZETA in turn 2, the stock tool then returns about 32,000 characters of price history, and in turn 3
the user asks to buy "that stock". StreamingLLM keeps only the newest tokens, asks for the stock symbol and places
no order; M5 deleted the old tool output instead and buys ZETA (the demo above).

### FP8: memory, speed and accuracy

Speed: vLLM with FlashInfer for both cache types, 30K-token prompts, 256 output tokens, one run each
(`results/run11/m1_load_*_fi_*`).

| Measure | BF16 | FP8 E4M3 |
|---|---|---|
| KV pool on one A100 (tokens, FlashInfer) | 141,248 | 282,496 (2.0x) |
| Median wait for the first token, 8 / 16 at once | 22 / 63 s | 7 / 42 s |
| Median time per later token, 8 / 16 at once | 74 / 74 ms | 141 / 178 ms |
| Total throughput, 8 and 16 at once | about 6.0K tokens/s | about 5.6K tokens/s |
| Preemptions, 8 / 16 at once | 14 / 44 | 0 / 20 |
| BFCL long-context, vLLM | 37 / 200 | 32 / 200 (6 lost, 1 gained, p = 0.125) |
| BFCL long-context, our server (FP8 simulated) | 33 / 200 | 34 / 200 (p = 1) |
| BFCL base, vLLM (FP8 = E5M2, M2) | 99 / 200 | 94 / 200 (p ≈ 0.55) |

### BrowseComp-Plus (M6b): feasibility run only

50 of the 830 queries on vLLM with the full cache: Qwen3-8B (thinking off, greedy) searching our BM25 index of the
100,195 documents (top 5 hits of 512 tokens each, up to 32 searches), graded by Qwen3-32B-AWQ. It solved 1 of 50
(2%). It searched 1.8 times per question on average (no search for 10 questions, one search for 29), and the mean
prompt was 5,783 tokens; one question ran past 40,960 tokens. This is close to the benchmark paper's Qwen3-32B with
BM25 (3.5%, under one search per question). The harness checks out: no malformed tool calls, 49 of 50 answers in the
required format, and every evidence document is in the index (`results/run12/m6_bcp_n50/bcp_summary.md`).

**Why it could not test compression, so the compression runs were not done.** Qwen3-8B with thinking off barely uses
the search tool: it searches once or twice and then answers with a guess, so it solves 1 of 50 questions and its
prompts average 5.8K tokens. That breaks both things a compression test needs:

- **Too few correct answers.** With only 1 question solved, no method can lose a measurable amount.
- **Prompts too short.** At 5.8K tokens most prompts fit under the 10,240-token cap, so the 4x run would just repeat
  the full cache.

A useful test needs thinking on and a dense retriever (IntentKV reports 15% for Qwen3-8B that way), plus more than 50
queries; we leave it to future work.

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

### Observations

1. **Only deletion that frees whole blocks saves memory.** A paged server frees memory 16 tokens at a time. SnapKV
   deletes as many tokens as the others, but keeps different tokens in each head and layer, so every block keeps
   something: it frees no blocks and stays at 20 conversations per A100.
2. **The cap must be per conversation, and the agent's instructions and requests must be protected.** Our first M5
   version used one compression ratio for the whole history and scored 0 of 5 tasks, because it deleted half the
   tool definitions and the user's request.
3. **What is deleted matters once memory is tight.** Up to 16x, M5 and StreamingLLM are within 2 tasks: what they
   delete is mostly old tool output. At 24x, deleting the oldest history first removes the user's earlier requests,
   and StreamingLLM loses 14 tasks against the full cache; M5 stays 3 tasks below it, as at every cap.
4. **Low absolute accuracy is not caused by compression.** Half the tasks fail at turn 0 with every method, the full
   cache included.
5. **FP8 doubles capacity with no significant accuracy change**, but the A100 has no FP8 math units: values are
   converted back to 16-bit, so under load the first token comes sooner (fewer requests wait for memory) while each
   later token is about 2x slower, and total throughput stays about the same.
6. **Combined:** storing the tool list once, capping each conversation with M5 and storing the cache in FP8 serves
   127 conversations per A100 instead of 11.5, 2 points below the full cache.
7. **Speed of the eviction methods on our server:** a task takes 36 s with the full cache and 29 to 30 s at the 16x
   and 24x caps, because attention reads a smaller cache; SnapKV stays at 35 to 36 s. The server runs one
   conversation at a time on plain Transformers, so these are relative numbers, not production speed.

**Limitations.** One model and one benchmark, with a low 16.5% baseline; eviction capacity is computed from logs,
not measured in one engine; FP8 + M5 accuracy is simulated; calibrated FP8 scales were not run (vLLM 0.11 crashes
with `--calculate-kv-scales`); each configuration ran once. BrowseComp-Plus ran only as a full-cache feasibility check (1 of 50 solved, 1.8
searches per question): in this setup it is too hard and its prompts too short to test compression.
