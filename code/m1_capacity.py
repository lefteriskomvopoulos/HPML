"""M0/M1: does an FP8 KV cache run on our A100, how many 32K-token sessions fit (BF16 vs FP8),
and does FP8 change the model's greedy answers?

vLLM prints the capacity itself while starting up (read from its block pool, not estimated):
    "GPU KV cache size: N tokens"
    "Maximum concurrency for 32,768 tokens per request: X.XXx"   <- sessions per GPU
m1_capacity.sbatch greps those lines from the log. This script adds a quick quality check:
greedy answers to fixed prompts, saved to JSON so the BF16 and FP8 runs can be compared.

kv-dtype "fp8" = E4M3 with default scales (1.0). --calc-kv-scales (M4) makes vLLM compute k_scale/v_scale
from the data instead (vLLM's calculate_kv_scales); answers are then compared with BF16 and with scales 1.0.
"""
import argparse
import json
import time

from vllm import LLM, SamplingParams

PROMPTS = [
    "You are a file-system agent. The user says: 'move report.txt into the archive folder, "
    "then show me what is left in the current folder.' List the tool calls you would make, in order.",
    "Write a Python function that merges two sorted lists in linear time.",
    "In three sentences, explain why a KV cache speeds up autoregressive decoding.",
]

ap = argparse.ArgumentParser()
ap.add_argument("--kv-dtype", default="auto", help="auto = BF16 cache, fp8 = FP8 E4M3 cache")
ap.add_argument("--max-len", type=int, default=32768)
ap.add_argument("--calc-kv-scales", action="store_true",
                help="FP8 only: compute k/v scales from the data instead of using 1.0")
ap.add_argument("--out", required=True)
a = ap.parse_args()

t0 = time.time()
llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16", kv_cache_dtype=a.kv_dtype,
          max_model_len=a.max_len, gpu_memory_utilization=0.90, seed=0,
          calculate_kv_scales=a.calc_kv_scales)
load_s = time.time() - t0

# Thinking mode off in every condition: long hidden reasoning would inflate the cache and the variance.
tok = llm.get_tokenizer()
texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                 add_generation_prompt=True, enable_thinking=False)
         for p in PROMPTS]

t0 = time.time()
outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=256))
gen_s = time.time() - t0

res = {"kv_dtype": a.kv_dtype, "calc_kv_scales": a.calc_kv_scales, "max_len": a.max_len, "load_s": round(load_s, 1),
       "gen_s": round(gen_s, 2), "answers": [o.outputs[0].text for o in outs]}
with open(a.out, "w") as f:
    json.dump(res, f, indent=2)
for p, ans in zip(PROMPTS, res["answers"]):
    print(f"\n--- PROMPT: {p[:60]}...\n{ans}")
print(f"\nload {load_s:.0f}s, generate {gen_s:.1f}s -> {a.out}")
