"""M6 anchor: a thinking-off proxy in front of vllm serve, so BFCL's Qwen3-8B-FC runs on vLLM exactly as on
m6_kvpress_server.py (full cache) and the two can be compared task by task.

    python m6_vllm_proxy.py --upstream http://localhost:8000 --port 1053 --log results/m6/<run>/server_requests.jsonl

Each POST /v1/completions gets the same treatment as on the kvpress server:
  - the empty think block "<think>\\n\\n</think>\\n\\n" after a final "<|im_start|>assistant\\n" (thinking off);
  - prompts over --max-model-len - 2 tokens are rejected with the same HTTP 400 (counted with vLLM's /tokenize);
  - max_tokens = min(requested, --max-gen, max-model-len - prompt tokens).
Everything else (GET /v1/models, /health) is passed through. The log has the kvpress server's fields, so
m6_turns.py reads it unchanged: cache = paged = tokens seen (full cache), decode_s = wall time of the request.
Stdlib only (runs in ~/envs/bfcl).
"""
import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--upstream", default="http://localhost:8000")
ap.add_argument("--port", type=int, default=1053)
ap.add_argument("--max-gen", type=int, default=1024)
ap.add_argument("--max-model-len", type=int, default=40960)
ap.add_argument("--log", default=None)
a = ap.parse_args()

NO_THINK = "<think>\n\n</think>\n\n"
GEN_PROMPT = "<|im_start|>assistant\n"
LOCK = threading.Lock()


def upstream(method, path, body=None):
    req = urllib.request.Request(a.upstream + path, data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except urllib.error.URLError as e:    # vllm not up yet (startup health checks) or gone
        return 502, json.dumps({"object": "error", "message": f"upstream: {e.reason}", "code": 502}).encode()


def log(rec):
    if a.log:
        with LOCK, open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")


class H(BaseHTTPRequestHandler):
    def send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(*upstream("GET", self.path))

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path != "/v1/completions":
            return self.send(*upstream("POST", self.path, body))
        req = json.loads(body)
        if isinstance(req.get("prompt"), str) and req["prompt"].endswith(GEN_PROMPT):
            req["prompt"] += NO_THINK
        t0 = time.time()
        code, tb = upstream("POST", "/tokenize", json.dumps({"model": req.get("model"), "prompt": req["prompt"]}).encode())
        if code != 200:
            return self.send(code, tb)
        n = json.loads(tb)["count"]
        if n > a.max_model_len - 2:
            log({"t": t0, "prompt_tokens": n, "overflow": True})
            msg = (f"This model's maximum context length is {a.max_model_len} tokens. "
                   f"However, your prompt has {n} tokens.")
            return self.send(400, json.dumps({"object": "error", "message": msg, "type": "BadRequestError",
                                              "code": 400}).encode())
        req["max_tokens"] = min(req.get("max_tokens") or a.max_gen, a.max_gen, a.max_model_len - n)
        code, out = upstream("POST", self.path, json.dumps(req).encode())
        if code == 200:
            o = json.loads(out)
            log({"t": t0, "prompt_tokens": n, "reused": 0, "prefilled": n, "reset": False, "n_total": n,
                 "target": n, "cache_len": n, "compressed": False, "paged_tokens": n,
                 "gen_tokens": o.get("usage", {}).get("completion_tokens"), "finish": o["choices"][0].get("finish_reason"),
                 "prefill_s": 0.0, "decode_s": round(time.time() - t0, 3)})
        self.send(code, out)

    def log_message(self, *args):
        pass


print(f"m6 vllm proxy: {a.upstream} -> :{a.port}  max_gen={a.max_gen} max_model_len={a.max_model_len}", flush=True)
ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
