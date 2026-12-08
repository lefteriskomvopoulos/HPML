# KV Cache Management for Long-Context LLM Agents

ECE-GY 9143 High Performance Machine Learning, Fall 2026
Shreyansh Saurabh (ss21034) and Eleftherios Komvopoulos (ek4538)

How far can the KV cache of Qwen3-8B shrink, through FP8 quantization or eviction, before a long-running
agent starts failing? And how many more agent sessions can one A100 40GB then serve?
Full plan: `KV Cache Management for Long-Context LLM Agents.pdf`.

## Status (Nov 12, 2026)

**Done: M0 to M3.** M0-M2 (before the midpoint): one A100-SXM4-40GB, Qwen3-8B, vLLM 0.11.0.
Both caches run on the Triton backend, so the cache format is the only difference.

| | BF16 cache | FP8 (E5M2) cache |
|---|---|---|
| KV pool, tokens (max length 32K) | 136,928 | 273,904 |
| 32K-token sessions | 4.18 | 8.36 |
| BFCL multi-turn base, 200 tasks | 49.5% (99) | 47.0% (94) |
| BFCL generation time, 16 threads | 2,008 s | 2,187 s |

- **Capacity** (`results/run2/`, `results/run5/`): the weights take 15.27 GiB, which leaves 18.81 GiB for the KV
  cache at `gpu_memory_utilization=0.90`. BF16 matches the analytical
  2 (K, V) × 36 layers × 8 KV heads × 128 dims × 2 B = 144 KiB per token.
- **FP8 on the A100 needs our patch.** For an FP8 cache vLLM falls back to Triton, which has no E4M3 on sm80,
  and vLLM 0.11 hard-codes E4M3 in three places, so both FP8 formats crashed. `code/patch_vllm_fp8_e5m2.sh`
  makes E5M2 work: the query stays BF16, and K/V are converted to BF16 as they are read. FP8 is therefore
  storage only on the A100. Calibrated KV scales apply only to E4M3, so they need another route.
- **Load test** (30K-token prompts, 256 output tokens, concurrency 2/4/8/16, one run each): preemptions are
  0/0/14/30 for BF16 and 0/0/0/13 for FP8. Total throughput is about 3.0K tok/s for BF16 and 2.3-2.5K for FP8.
  FP8 has lower median TTFT at concurrency ≥ 4 but higher TPOT at ≥ 8. Prefilling 30K tokens is
  compute-bound, so the extra capacity does not raise throughput.
- **BFCL** (`results/run7/`, bfcl-eval 2026.3.23, thinking on, temperature 0.001): comparing the two runs task by
  task, 81 tasks fail in both, 20 only with BF16 and 25 only with FP8. McNemar gives p ≈ 0.55, so no difference
  is detectable. Prompts average 6.6K tokens and stay under 20K, with a 97.7% prefix-cache hit rate and no
  preemptions. This category never fills even the BF16 pool, so testing compression needs longer histories:
  BFCL long-context and BrowseComp-Plus.
- Use the "Base" column of `score/data_multi_turn.csv`. "Overall" averages in three categories we did not run.

**M3: SnapKV on SCBench** (`results/run9/`, kvpress 0.5.5 on transformers, not vLLM). The shared context is
compressed once and then answers 5 requests. 50 rows per task, contexts cropped to 32K tokens with the answers
kept at their original depth, greedy, thinking off, substring hit. *Query-aware* compresses with request 1 in
the observation window; *query-agnostic* compresses the context alone. Accuracy at 2x compression:

| | full cache | query-aware, request 1 | query-aware, requests 2-5 | query-agnostic |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct, `kv` | 0.86 | 0.72 | 0.13 | 0.07 |
| Qwen2.5-7B-Instruct, `prefix_suffix` | 0.82 | 0.56 | 0.03 | 0.06 |
| Qwen3-8B, `kv` | 1.00 | 0.96 | 0.31 | 0.11 |
| Qwen3-8B, `prefix_suffix` | 0.34 | 0.36 | 0.04 | 0.05 |

- **A query-aware cache serves only the question it was compressed for.** Later requests fall to about the
  query-agnostic level, on both models and both tasks. Standard errors are about ±0.07 for request 1 and ±0.03
  for requests 2-5.
- **Without the question, SnapKV cannot do exact retrieval:** below 0.45 already at 1.33x, near 0 from 4x on.
  Its observation window is the end of the context, which says nothing about which key will be asked for.
- **Qwen3 is weak on `prefix_suffix` even with the full cache** (0.34). It often makes up a word by joining the
  prefix and suffix; this is not a scoring artifact. That panel says little about compression.
- **Against the paper** (`results/run9/scbench_comparison.md`): SCBench's findings reproduce qualitatively (first
  query fine, later ones fail; sharp drop by 4x; SnapKV near 0 on both tasks). Not numerically: SCBench has no
  Qwen2.5-7B or Qwen3, uses ~120K contexts, and tests SnapKV only at ~30x, where even request 1 is at 0. Our
  milder ratios show the query-aware vs agnostic gap their Table 5 cannot.
- All ratios, with error bars: `results/run9/m3_tables.md` and `m3_scbench.png`.

**Compute left:** about 1,120 of 18,000 GPU-minutes on `ece_gy_9143_b-2026fa` (≈ 18.5 A100-hours), as of Nov 12.

**After the midpoint**
1. ~~SnapKV in kvpress, checked against the published SCBench results.~~ Done (M3 above).
2. E4M3 with calibrated scales through another route (FlashInfer backend or a newer vLLM).
3. Our turn-aware block-level eviction in kvpress.
4. 2x/4x/8x compression sweep on BFCL (long-context) and BrowseComp-Plus, with accuracy turn by turn.
5. A repeated BF16 BFCL run, to measure how much results vary between repeats.

## Layout

```
code/
  setup_vllm_env.sh / .sbatch   one-time setup, run as a job: Python 3.12 venv + vLLM 0.11.0 + Qwen3-8B
  m1_capacity.py / .sbatch      KV pool size and max 32K sessions per cache dtype, plus greedy answers to compare
  m1_load.sbatch                vllm serve + vllm bench serve at concurrency 2/4/8/16, plus /metrics counters
  patch_vllm_fp8_e5m2.sh        3-line fix to vLLM 0.11's Triton path so fp8_e5m2 works on sm80 (keeps .orig backups)
  setup_bfcl_env.sh             BFCL evaluator in its own venv (~/envs/bfcl), with an import check
  m2_bfcl.sbatch KV [CAT]       vllm serve + bfcl generate/evaluate for one cache type, plus /metrics counters
  setup_kvpress_env.sh / .sbatch  one-time M3 setup, run as a job: ~/envs/kvpress (kvpress 0.5.5) + models + SCBench
  m3_scbench_snapkv.py          SnapKV (kvpress) on one SCBench task: compress the shared context once, answer every request
  m3_scbench.sbatch M T MODE R  one model/task/mode over eviction ratios R (0 = full cache); resumes by resubmitting
  m3_summarize.py               accuracy per request index for each M3 output file
  m3_report.py DIR [OUT]        M3 report tables (m3_tables.md) and figure (m3_scbench.png); needs matplotlib
  m6_kvpress_server.py          OpenAI-compatible /v1/completions on transformers + kvpress, one compressed session cache
                                kept across BFCL steps (press none/snapkv/streaming_llm/turn_aware, global ratio)
  m6_bfcl.sbatch PRESS RATIO    the server + bfcl generate/evaluate on a fixed task subset (LIMIT, default 50)
  m6_turns.py ROOT...           accuracy after each turn (from BFCL's score file) + cache size from the server log
  m6_vllm_proxy.py              thinking-off proxy in front of vllm serve (same think block, 40,960 limit, max-gen)
  m6_vllm.sbatch [KV]           anchor: the same tasks on vllm serve + the proxy (full cache, or another KV dtype)
  m6_report.py ROOT...          M6 tables (m6_tables.md, McNemar vs full cache) and figures (m6_turns.png,
                                m6_frontier.png = accuracy vs blocks freed); needs matplotlib for the figures
  setup_bcp_env.sh              BrowseComp-Plus, one time (64 GB job): ~/envs/bcp, decrypted queries, BM25 index, judge weights
  m6_bcp_prep.py                decrypts the queries, builds the BM25 index (Lucene formula, k1 0.9, b 0.4)
  m6_bcp_agent.py               search agent over /v1/completions (top-5 hits x 512 tokens, up to 32 searches, greedy)
  m6_bcp_judge.py RUN...        Qwen3-32B-AWQ judge + summary (accuracy, completion, evidence recall after k searches)
  m6_bcp.sbatch PRESS [RATIO]   agent on vllm (PRESS=vllm) or the kvpress server (ratio, or b<tokens> budget as in
                                m6_bfcl.sbatch), then the judge, in one job
results/
  run1/                         Python 3.9 crash (jobs 26360, 26363), then the first capacity run (jobs 26378, 26379)
  run2/                         BF16 capacity and load on Triton (jobs 26394-26396); E5M2 crash logs
  run5/                         FP8-E5M2 capacity and load with the patch (runs 3-4 were failed patch attempts)
  run6/                         BFCL crash at import: qwen_agent needs soundfile (jobs 27118, 27119)
  run7/                         BFCL multi_turn_base, BF16 vs FP8-E5M2 (jobs 27265, 27266)
  run9/                         M3 SnapKV on SCBench, 2 models x 2 tasks x 2 modes (36 files): tables, figure and
                                paper comparison. Final results from jobs 28730, 28801, 28919-28921, 28924, 29081,
                                29652, 29745; the other logs are smoke tests and runs superseded by harness fixes
```

## Running on the cluster (gotchas we hit)

- **Use Cloud Bursting, not Torch.** Submit from the Cloud Bursting shell in Open OnDemand:
  `--account=ece_gy_9143_b-2026fa --partition=c12m85-a100-1`. From `torch-login` the course account is
  rejected with "Invalid Slurm account".
- **Submitting from a Jupyter terminal:** run `unset SLURM_GET_USER_ENV` before `sbatch`. Otherwise the job
  is held with `user_env_retrieval_failed_requeued_held`.
- **Install in a job, not on the login node.** The Torch login node killed pip/uv three times.
  Cloud Bursting's `python` is 3.9, which vLLM 0.11 cannot import (`X | None` syntax), so
  `setup_vllm_env.sh` has uv fetch Python 3.12.
- **Storage:** the venv is in `~/envs/vllm` and the model in `/scratch/$USER/hf_cache`. Both persist across jobs,
  so setup is one-time per user. Each of us needs our own setup run.

Order: put the files of `code/` in `~/HPML-Project`, then:

```
cd ~/HPML-Project && mkdir -p logs results && unset SLURM_GET_USER_ENV
jid=$(sbatch --parsable setup_vllm_env.sbatch) && sbatch --dependency=afterok:$jid m1_capacity.sbatch
bash patch_vllm_fp8_e5m2.sh      # once after setup; re-running setup_vllm_env.sh wipes the venv, so re-patch after it
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
sbatch m1_load.sbatch auto && sbatch m1_load.sbatch fp8_e5m2
bash setup_bfcl_env.sh && sbatch m2_bfcl.sbatch auto && sbatch m2_bfcl.sbatch fp8_e5m2   # BFCL, about 35 min each
jid=$(sbatch --parsable setup_kvpress_env.sbatch)                                       # M3 setup
LIMIT=2 MAXCTX=8192 sbatch --dependency=afterok:$jid m3_scbench.sbatch Qwen/Qwen2.5-7B-Instruct scbench_kv query_aware "0 0.5"
# M3 grid, per model (Qwen/Qwen2.5-7B-Instruct, Qwen/Qwen3-8B) and task (scbench_kv, scbench_prefix_suffix).
# Query-aware skips ratio 0: the query-agnostic r0 run is the full cache for both. A ratio takes ~10 min for
# Qwen2.5 and ~30 min for Qwen3, so 5 Qwen3 ratios overrun 2 h: resubmit the same line, finished ratios are skipped.
sbatch --time=02:00:00 m3_scbench.sbatch Qwen/Qwen3-8B scbench_kv query_agnostic "0 0.25 0.5 0.75 0.875"
sbatch --time=02:00:00 m3_scbench.sbatch Qwen/Qwen3-8B scbench_kv query_aware    "0.25 0.5 0.75 0.875"
python m3_summarize.py results/m3/*.jsonl                  # quick per-request check
python m3_report.py results/m3 .                           # tables + figure (needs matplotlib; run locally)
# M6: compression sweep on BFCL multi_turn_long_context (thinking off), ~/envs/kvpress + ~/envs/bfcl.
# Copy m6_*.py next to the sbatch. LIMIT tasks (default 50), the same ids in every job; a timed-out job resumes
# when resubmitted. Generation stops 10 min before --time. Another account: sbatch --account=... --partition=...
LIMIT=5 sbatch --time=00:45:00 m6_bfcl.sbatch none 0        # probe: s/task and max history before the sweep
sbatch m6_bfcl.sbatch none 0                                # full cache on the same server: the baseline
for r in 0.5 0.75 0.875; do sbatch m6_bfcl.sbatch snapkv $r; sbatch m6_bfcl.sbatch streaming_llm $r; done
~/envs/bfcl/bin/python m6_turns.py results/m6/*/           # accuracy after each turn, kept / paged cache fraction
for r in 0.25; do sbatch m6_bfcl.sbatch snapkv $r; sbatch m6_bfcl.sbatch streaming_llm $r; done   # 1.33x
LIMIT=200 sbatch m6_vllm.sbatch                             # anchor: vLLM, full cache, same ids (needs ~/envs/vllm)
python m6_report.py results/m6/*__n200                      # tables + figures (needs matplotlib; run locally)
# M6 BrowseComp-Plus: setup once as a 64 GB job, then the full-cache feasibility check, then the budget runs
sbatch --gres=gpu:1 --mem=64GB --time=01:30:00 --output=logs/setup_bcp_%j.txt --wrap "bash setup_bcp_env.sh"
LIMIT=50 sbatch m6_bcp.sbatch vllm                          # 50 of the 830 queries on vLLM + Qwen3-32B judge
LIMIT=50 sbatch --time=04:00:00 m6_bcp.sbatch none 0        # full cache on the kvpress server
for p in turn_aware streaming_llm; do for b in b10240 b2560; do
  LIMIT=50 sbatch --time=04:00:00 m6_bcp.sbatch $p $b; done; done   # 4x / 16x budgets, as on BFCL
```

Before each new run, archive the previous one:
`mkdir -p runs/runN && mv logs results runs/runN/ && mkdir -p logs results`.
