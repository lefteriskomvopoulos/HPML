# KV Cache Management for Long-Context LLM Agents

ECE-GY 9143 High Performance Machine Learning, Fall 2026
Shreyansh Saurabh (ss21034) and Eleftherios Komvopoulos (ek4538)

How far can the KV cache of Qwen3-8B shrink, through FP8 quantization or eviction, before a long-running
agent starts failing? And how many more agent sessions can one A100 40GB then serve?
Full plan: `KV Cache Management for Long-Context LLM Agents.pdf`.

## Status (Nov 9, 2026)

**Done: M0 to M2, everything planned before the midpoint.** One A100-SXM4-40GB, Qwen3-8B, vLLM 0.11.0.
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

**Before the midpoint (Thu, Nov 12):** the 2-page midpoint report. Shreyansh: please send your contributions.

**After the midpoint**
1. SnapKV in kvpress, checked against the published SCBench results.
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
results/
  run1/                         Python 3.9 crash (jobs 26360, 26363), then the first capacity run (jobs 26378, 26379)
  run2/                         BF16 capacity and load on Triton (jobs 26394-26396); E5M2 crash logs
  run5/                         FP8-E5M2 capacity and load with the patch (runs 3-4 were failed patch attempts)
  run6/                         BFCL crash at import: qwen_agent needs soundfile (jobs 27118, 27119)
  run7/                         BFCL multi_turn_base, BF16 vs FP8-E5M2 (jobs 27265, 27266)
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
```

Before each new run, archive the previous one:
`mkdir -p runs/runN && mv logs results runs/runN/ && mkdir -p logs results`.
