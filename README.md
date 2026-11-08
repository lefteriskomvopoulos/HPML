# KV Cache Management for Long-Context LLM Agents

ECE-GY 9143 High Performance Machine Learning, Fall 2026
Shreyansh Saurabh (ss21034) and Eleftherios Komvopoulos (ek4538)

How far can the KV cache of Qwen3-8B shrink, through FP8 quantization or eviction, before a long-running
agent starts failing? And how many more agent sessions can one A100 40GB then serve?
Full plan: `KV Cache Management for Long-Context LLM Agents.pdf`.

## Status (Nov 8, 2026)

**Done**
- **Environment:** vLLM 0.11.0 on NYU Cloud Bursting. Dependencies are resolved as they were at vLLM 0.11.0's
  release, and Qwen3-8B is downloaded.
- **Capacity on one A100-SXM4-40GB** (job 26379, `results/run1/`). The weights take 15.27 GiB, which leaves
  18.81 GiB for the KV cache at `gpu_memory_utilization=0.90`. The numbers come from vLLM's block pool, not an estimate:

  | KV cache | Tokens in pool | 32K-token sessions |
  |---|---|---|
  | BF16 | 136,928 | 4.18 |
  | FP8 | 273,872 | 8.36 |

  BF16 matches the analytical 2 (K, V) × 36 layers × 8 KV heads × 128 dims × 2 B = 144 KiB per token.
- **FP8 finding:** E4M3, the format we planned, crashes on the A100 in vLLM 0.11. FlashAttention has no FP8
  cache on sm80, so vLLM falls back to its Triton backend, and Triton supports only E5M2 on sm80
  (`type fp8e4nv not supported in this architecture`). vLLM's calibrated KV scales apply only to E4M3.

**Running (run2, results will be added to `results/run2/`)**
- BF16 vs FP8-E5M2, both on the Triton backend so only the cache format differs. The runs measure capacity
  and compare greedy answers, then run load tests with 2, 4, 8 and 16 concurrent 30K-token requests. They
  record throughput, TTFT and TPOT at p50/p99, preemptions and KV usage.

**Before the midpoint (Thu, Nov 12)**
1. BFCL v3 multi-turn baseline accuracy with BF16 vs FP8, and the token length of the task histories.
2. Midpoint report (2 pages).

**After the midpoint**
1. SnapKV in kvpress, checked against the published SCBench results.
2. E4M3 with calibrated scales through another route (FlashInfer backend or a newer vLLM).
3. Our turn-aware block-level eviction in kvpress.
4. 2x/4x/8x compression sweep on BFCL and BrowseComp-Plus, with accuracy turn by turn.

## Layout

```
code/
  setup_vllm_env.sh / .sbatch   one-time setup, run as a job: Python 3.12 venv + vLLM 0.11.0 + Qwen3-8B
  m1_capacity.py / .sbatch      KV pool size and max 32K sessions per cache dtype, plus greedy answers to compare
  m1_load.sbatch                vllm serve + vllm bench serve at concurrency 2/4/8/16, plus /metrics counters
results/
  run1/                         Python 3.9 crash (jobs 26360, 26363), then the first capacity run (jobs 26378, 26379)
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
VLLM_ATTENTION_BACKEND=TRITON_ATTN sbatch m1_load.sbatch auto        # and: ... m1_load.sbatch fp8_e5m2
```

Before each new run, archive the previous one:
`mkdir -p runs/runN && mv logs results runs/runN/ && mkdir -p logs results`.
