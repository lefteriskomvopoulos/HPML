"""M6: an OpenAI-compatible /v1/completions server on transformers + kvpress, so BFCL runs unchanged on a compressed cache.

BFCL (Qwen/Qwen3-8B-FC handler, --skip-server-setup) builds the full prompt itself and POSTs it to /v1/completions on
every step, the same way it talks to `vllm serve` in M2. This server answers those requests from a KV cache that is
compressed as the conversation grows, and keeps that cache between requests:

  - One session cache. Within a BFCL task each prompt extends the previous one (with thinking off, see below), so only
    the new tokens are prefilled onto the compressed cache. Evicted tokens stay gone, as they would in a real serving
    system, and old turns are compressed again on later steps. A prompt that does not extend the cached one (next task)
    resets the cache. Run BFCL with --num-threads 1.
  - Global target. After each prefill the cache is cut to ceil((1 - ratio) x tokens seen so far), so "ratio 0.5" means
    2x for the whole history, not 2x applied again on every step (which would shrink old turns geometrically).
  - Budget mode (--budget N, replaces --ratio): how a paged server with prefix caching would run many sessions. The
    leading system message (instructions + tool definitions) is the same for every session of an agent, so it is
    stored once and shared: it is never evicted and does not count. A session is compressed only once its own tokens
    pass N, and then back to N, so N fixes the memory per session and with it the sessions per GPU:
    N = 20480 / 10240 / 5120 is 2x / 4x / 8x of the 40,960-token context. (Under the global target, compression
    starts at the first request, when the cache is only the tool definitions and the query.)
  - Positions. Every cache slot keeps its original token position (per layer and KV head; SnapKV keeps different
    tokens per head). New tokens get RoPE positions that continue the original sequence, not the compressed length.
    The positions also give the paged footprint: the 16-token blocks of the original sequence that still hold a kept
    token in any layer or head, i.e. what vLLM could NOT free. Token-level eviction (SnapKV) frees few whole blocks.
  - Protected tail. The last --protect-tail tokens of each prompt are never evicted (SnapKV's observation window).
    The generated tokens and the injected empty think block sit after them, so dropping them before the next request
    is a plain crop.
  - FP8 cache (--fp8-cache): every key and value is rounded to FP8 E4M3 when it is stored (scale 1.0, saturating at
    +-448, as vLLM's --kv-cache-dtype fp8 stores them without calibration) and kept as BF16, so attention, eviction
    and the next steps all see the rounded values. This tests accuracy with eviction and FP8 together; it does not
    save memory here (a real FP8 cache halves the bytes per token, measured in M1).

--press:
  none           full cache (the baseline; same server, so the only difference is the cache)
  snapkv         kvpress SnapKVPress scores (window = last --window prompt tokens), top-k over the whole cache
  streaming_llm  keep the first --n-sink tokens and the most recent ones (StreamingLLM)
  turn_aware     M5: imported from m5_turn_aware.py (class TurnAwarePolicy), see Policy below for the contract

--no-think (default): appends Qwen3's empty "<think>\\n\\n</think>\\n\\n" after the final "<|im_start|>assistant\\n",
exactly what enable_thinking=False does in its chat template. BFCL then stores no reasoning, so earlier prompts stay
exact prefixes of later ones, and decoding up to 4096 thinking tokens per call on transformers is not affordable.

--max-model-len: Qwen3-8B has 40,960 positions, and long_context histories can pass that (43K seen). vLLM rejects such a
prompt and BFCL records the task as failed ("Error during inference"); this server does the same, so the full-cache
baseline matches vLLM. Compression does not help here: kept tokens keep their original positions.

Per-request stats go to --log (JSONL): reused/prefilled tokens, cache size vs target, paged footprint, timings.

    python m6_kvpress_server.py --model Qwen/Qwen3-8B --press snapkv --ratio 0.5 --port 1053 --log results/m6/x.jsonl
    curl localhost:1053/v1/completions -d '{"prompt": "<|im_start|>user\\nhi<|im_end|>\\n<|im_start|>assistant\\n"}'
"""
import argparse
import importlib
import json
import math
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from kvpress import SnapKVPress

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--served-name", default=None, help="model id reported by /v1/models (default: --model)")
ap.add_argument("--press", default="none", choices=["none", "snapkv", "streaming_llm", "turn_aware"])
ap.add_argument("--ratio", type=float, default=0.0, help="fraction of the history evicted (0.5/0.75/0.875 = 2x/4x/8x)")
ap.add_argument("--budget", type=int, default=0,
                help="budget mode (replaces --ratio): tokens per session, not counting the shared system prompt; "
                     "20480/10240/5120 = 2x/4x/8x of the context. 0 = off")
ap.add_argument("--window", type=int, default=64, help="SnapKV observation window (tokens)")
ap.add_argument("--kernel", type=int, default=5, help="SnapKV pooling kernel")
ap.add_argument("--n-sink", type=int, default=4, help="StreamingLLM sink tokens")
ap.add_argument("--protect-tail", type=int, default=64, help="last N prompt tokens are never evicted")
ap.add_argument("--block", type=int, default=16, help="vLLM block size, for the paged footprint")
ap.add_argument("--fp8-cache", action="store_true", help="round stored keys/values to FP8 E4M3 (see docstring)")
ap.add_argument("--think", action="store_true", help="leave thinking on (default: off, see docstring)")
ap.add_argument("--max-gen", type=int, default=1024, help="cap on new tokens per call, below BFCL's max_tokens")
ap.add_argument("--max-model-len", type=int, default=40960,
                help="reject longer prompts with HTTP 400, as `vllm serve --max-model-len 40960` does in M2")
ap.add_argument("--port", type=int, default=1053)
ap.add_argument("--log", default=None)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                ("mps" if torch.backends.mps.is_available() else "cpu"))
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(
    a.model, dtype=torch.bfloat16 if a.device == "cuda" else torch.float32, attn_implementation="sdpa").to(a.device)
model.eval()
layers = model.model.layers
NO_THINK = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
GEN_PROMPT = "<|im_start|>assistant\n"
IM_START, IM_END = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
eos = model.generation_config.eos_token_id
EOS = set(eos if isinstance(eos, list) else [eos])


def segments(ids):
    """Chat messages of the prompt as token spans: [{start, end, role, kind, turn}], end exclusive, covering
    <|im_start|> to <|im_end|>\\n. kind is the role, except user messages that hold tool output, which are "tool".
    turn = index of the user query the message belongs to (system/tools = -1). Anything after the last <|im_end|>
    (the generation prompt) is one "generation_prompt" segment."""
    segs, turn, i, n = [], -1, 0, len(ids)
    while i < n:
        if ids[i] != IM_START:
            i += 1
            continue
        j = i + 1
        while j < n and ids[j] != IM_END:
            j += 1
        head = tok.decode(ids[i + 1:min(j, i + 8)])
        role = head.split("\n", 1)[0].strip()
        kind = role
        if role == "user":
            if tok.decode(ids[i + 1:min(j, i + 12)]).split("\n", 1)[-1].startswith("<tool_response>"):
                kind = "tool"
            else:
                turn += 1
        end = min(j + 2, n) if j < n else n          # include <|im_end|> and the newline after it
        segs.append({"start": i, "end": end, "role": role, "kind": kind if j < n else "generation_prompt",
                     "turn": turn})
        i = end
    return segs


def system_end(ids):
    """End (exclusive, as in segments()) of the leading system message, 0 if the prompt does not start with one."""
    if not ids or ids[0] != IM_START or not tok.decode(ids[1:3]).startswith("system"):
        return 0
    j = ids.index(IM_END) if IM_END in ids else len(ids)
    return min(j + 2, len(ids))


class Policy:
    """Which cache slots to keep, called once per layer at the end of a compressing prefill.

    select(module, hidden_states, keys, values, kwargs, pos, ctx) -> LongTensor (num_kv_heads, ctx.n_keep), each row
    sorted ascending: the slot indices to keep for that head. Every head keeps the same number of slots (the cache
    is one tensor). A head-uniform method (block eviction) returns the same row for every head.
      keys/values  (1, num_kv_heads, L, head_dim), the whole cache of this layer including the new tokens
      pos          (num_kv_heads, L), original token position of every slot
      ctx          n_keep, n_total (tokens seen), protect_from (positions >= this MUST be kept), block,
                   protect_head (positions < this MUST be kept: the shared system prompt in budget mode, else 0),
                   segments (from segments(): the chat messages of the full prompt in original positions), layer
    """

    def select(self, module, hidden_states, keys, values, kwargs, pos, ctx):
        raise NotImplementedError


class ScorePolicy(Policy):
    """Keep the n_keep highest-scoring slots per head; the protected tail always wins."""

    def scores(self, module, hidden_states, keys, values, kwargs, pos, ctx):
        raise NotImplementedError

    def select(self, module, hidden_states, keys, values, kwargs, pos, ctx):
        s = self.scores(module, hidden_states, keys, values, kwargs, pos, ctx).float()
        s = s.masked_fill((pos >= ctx.protect_from) | (pos < ctx.protect_head), float("inf"))
        return s.topk(ctx.n_keep, dim=-1).indices.sort(dim=-1).values


class SnapKVPolicy(ScorePolicy):
    def __init__(self):
        # kvpress's score only; its compression_ratio is unused here (the target is global, see docstring)
        self.press = SnapKVPress(window_size=a.window, kernel_size=a.kernel)

    def scores(self, module, hidden_states, keys, values, kwargs, pos, ctx):
        return self.press.score(module, hidden_states, keys, values, None, kwargs)[0]


class StreamingLLMPolicy(ScorePolicy):
    def scores(self, module, hidden_states, keys, values, kwargs, pos, ctx):
        return pos.masked_fill(pos < a.n_sink, ctx.n_total)       # newest first, sinks kept like the tail


class Ctx:
    pass


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max      # 448


def fp8_round(x):
    """Round to FP8 E4M3 and back, scale 1.0, saturating (a plain cast would turn values past +-448 into NaN)."""
    return x.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(x.dtype)


class FP8Cache(DynamicCache):
    """DynamicCache whose stored keys/values are rounded to FP8 E4M3. The model calls update() with each step's new
    keys/values before attention, so the current tokens are rounded too, as in a real FP8 cache."""
    def update(self, key_states, value_states, *args, **kwargs):
        return super().update(fp8_round(key_states), fp8_round(value_states), *args, **kwargs)


class Session:
    def __init__(self):
        self.ids = []        # prompt tokens behind the cache (without the think block or generated tokens)
        self.cache = FP8Cache() if a.fp8_cache else DynamicCache()
        self.pos = [torch.empty(0, dtype=torch.long, device=a.device)] * len(layers)   # per layer, (H, L) once filled
        self.policy_on = False


S = Session()
policy = {"none": None, "snapkv": SnapKVPolicy, "streaming_llm": StreamingLLMPolicy,
          "turn_aware": lambda: importlib.import_module("m5_turn_aware").TurnAwarePolicy()}[a.press]
policy = policy() if policy else None
ctx = Ctx()


def hook(module, args, kwargs, output):
    if not S.policy_on:
        return output
    li = module.layer_idx
    cl = kwargs["past_key_values"].layers[li]
    keys, values, pos = cl.keys, cl.values, S.pos[li]
    ctx.layer = li
    idx = policy.select(module, kwargs["hidden_states"], keys, values, kwargs, pos, ctx)
    gidx = idx[None, :, :, None].expand(1, -1, -1, keys.shape[-1])
    cl.keys, cl.values = keys.gather(2, gidx).contiguous(), values.gather(2, gidx).contiguous()
    S.pos[li] = pos.gather(1, idx)
    return output


for layer in layers:
    layer.self_attn.register_forward_hook(hook, with_kwargs=True)


def crop_to(p):
    """Keep only cache slots with original position < p (drops last call's think block and generated tokens).
    Returns False if heads would end up with different lengths (p falls inside a compressed region)."""
    keep = []
    for li in range(len(S.cache.layers)):
        m = S.pos[li] < p
        counts = m.sum(-1)
        if not bool((counts == counts[0]).all()) or not bool(m[:, :int(counts[0])].all()):
            return False
        keep.append(int(counts[0]))
    for li, cl in enumerate(S.cache.layers):
        cl.keys, cl.values = cl.keys[:, :, :keep[li]], cl.values[:, :, :keep[li]]
        S.pos[li] = S.pos[li][:, :keep[li]]
    return True


class ContextOverflow(ValueError):
    pass


@torch.no_grad()
def complete(prompt, max_tokens, stop_ids, skip_special):
    t0 = time.time()
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) > a.max_model_len - 2:                  # BFCL's own check: input + 2 must fit
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps({"t": round(t0, 2), "prompt_tokens": len(ids), "overflow": True}) + "\n")
        raise ContextOverflow(f"This model's maximum context length is {a.max_model_len} tokens. "
                              f"However, your prompt has {len(ids)} tokens.")
    suffix = NO_THINK if (not a.think and prompt.endswith(GEN_PROMPT)) else []
    p = 0
    while p < min(len(ids), len(S.ids)) and ids[p] == S.ids[p]:
        p += 1
    reset = not (S.ids and p == len(S.ids) and (p < len(ids) or suffix) and crop_to(p))
    if reset:
        S.__init__()
        p = 0
    delta = ids[p:] + suffix
    n_total = p + len(delta)
    H = model.config.num_key_value_heads
    new_pos = torch.arange(p, n_total, device=a.device)
    S.pos = [torch.cat([lp.reshape(H, -1), new_pos.expand(H, -1)], dim=1) for lp in S.pos]

    cache_len = S.pos[0].shape[1]
    protect_from = max(n_total - max(a.protect_tail, len(suffix)), 0)
    if a.budget:      # budget mode: shared system prompt kept and not counted; the rest capped at --budget
        shared = min(system_end(ids), protect_from)
        n_keep = min(n_total, shared + max(a.budget, n_total - protect_from))
    else:
        shared = 0
        n_keep = max(math.ceil((1 - a.ratio) * n_total), n_total - protect_from)    # never below the protected tail
    # SnapKV needs more new tokens than its window; a shorter step is compressed at the next one (target is global)
    S.policy_on = (policy is not None and n_keep < cache_len
                   and (len(delta) > a.window or not isinstance(policy, SnapKVPolicy)))
    ctx.n_keep, ctx.n_total, ctx.block = n_keep, n_total, a.block
    ctx.protect_from, ctx.protect_head = protect_from, shared
    ctx.segments = segments(ids + suffix) if S.policy_on else None
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = model(input_ids=torch.tensor([delta], device=a.device), past_key_values=S.cache,
                position_ids=new_pos[None], logits_to_keep=1, use_cache=True)
    compressed, S.policy_on = S.policy_on, False
    if a.device == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()
    S.ids = ids
    kept = S.pos[0].shape[1]
    paged_blocks = torch.cat([lp.flatten() for lp in S.pos]).div(a.block, rounding_mode="floor").unique().numel()

    stops = EOS | set(stop_ids or [])
    gen, nxt, finish = [], int(out.logits[0, -1].argmax()), "length"
    for i in range(min(max_tokens, a.max_gen, a.max_model_len - n_total)):
        if nxt in stops:
            finish = "stop"
            break
        gen.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device=a.device), past_key_values=S.cache,
                    position_ids=torch.tensor([[n_total + i]], device=a.device), use_cache=True)
        nxt = int(out.logits[0, -1].argmax())
    if a.device == "cuda":
        torch.cuda.synchronize()
    t2 = time.time()
    text = tok.decode(gen, skip_special_tokens=skip_special)
    rec = {"t": round(t0, 2), "prompt_tokens": len(ids), "reused": p, "prefilled": len(delta), "reset": reset,
           "n_total": n_total, "target": n_keep if policy else n_total, "cache_len": kept, "compressed": compressed,
           "paged_tokens": paged_blocks * a.block, "shared_tokens": shared, "gen_tokens": len(gen), "finish": finish,
           "prefill_s": round(t1 - t0, 3), "decode_s": round(t2 - t1, 3),
           "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device == "cuda" else None}
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    return text, len(ids), len(gen), finish


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._send(200, {"status": "ok"})
        if self.path.startswith("/v1/models"):
            return self._send(200, {"object": "list", "data": [{"id": a.served_name or a.model, "object": "model"}]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/completions"):
            return self._send(404, {"error": "only /v1/completions"})
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = req["prompt"] if isinstance(req["prompt"], str) else req["prompt"][0]
        # temperature is ignored: greedy (BFCL asks for 0.001, which vLLM raises to 0.01, effectively greedy too)
        try:
            text, n_in, n_out, finish = complete(prompt, int(req.get("max_tokens") or 1024),
                                                 req.get("stop_token_ids"), req.get("skip_special_tokens", True))
        except ContextOverflow as e:
            return self._send(400, {"object": "error", "message": str(e), "type": "BadRequestError", "code": 400})
        self._send(200, {"id": f"cmpl-{time.time_ns()}", "object": "text_completion", "created": int(time.time()),
                         "model": req.get("model", a.model),
                         "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": None}],
                         "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}})

    def log_message(self, *args):
        pass


print(f"m6 server: model={a.model} press={a.press} ratio={a.ratio} budget={a.budget} think={a.think} port={a.port}",
      flush=True)
HTTPServer(("0.0.0.0", a.port), Handler).serve_forever()
