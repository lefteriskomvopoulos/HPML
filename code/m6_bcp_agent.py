"""M6 BrowseComp-Plus: a search agent for Qwen3-8B over /v1/completions (vllm serve + m6_vllm_proxy.py, or
m6_kvpress_server.py), so the same loop runs on the full cache and on every compressed cache.
    python m6_bcp_agent.py --data /scratch/$USER/bcp --out results/m6/<run> [--limit 50] [--threads 8]
The setup follows IntentKV (arXiv 2606.09916), which reports Qwen3-8B on BrowseComp-Plus: greedy decoding and up
to 32 tool calls per query. The prompt (QUERY_TEMPLATE_NO_GET_DOCUMENT) and the search tool (top 5 hits, each the
first 512 tokens of the document) are the official ones. The official Qwen client turns thinking on and samples;
here thinking is off (the server/proxy adds the empty think block), as in the BFCL runs.

The prompt is Qwen3's chat template with the search tool. The model's own text (including <tool_call>) goes back
verbatim as the assistant message, so each prompt extends the previous one and the server keeps its cache.
One JSON per query in <out>/runs/ (resumable: existing ones are skipped), with every step's search, the docids it
returned and the prompt size. m6_bcp_judge.py grades them.
"""
import argparse
import json
import os
import pickle
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
import Stemmer
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from m6_bcp_prep import analyze

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="m6_bcp_prep.py output (queries.jsonl, bm25/)")
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=50, help="queries, evenly spaced over the 830 (same ids in every run)")
ap.add_argument("--threads", type=int, default=8, help="1 for m6_kvpress_server.py (one session cache)")
ap.add_argument("--url", default="http://localhost:1053")
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--max-calls", type=int, default=32, help="tool calls per query")
ap.add_argument("--max-gen", type=int, default=1024)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--snippet-tokens", type=int, default=512)
a = ap.parse_args()

PROMPT = """You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search tool provided. Please perform reasoning and use the tool step by step, in an interleaved manner. You may use the search tool multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}"""
TOOLS = [{"type": "function", "function": {
    "name": "search",
    "description": f"Perform a search on a knowledge source. Returns top-{a.k} hits with docid, score, and snippet. "
                   "The snippet contains the document's contents (may be truncated based on token limits).",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query string"}},
                   "required": ["query"]}}}]
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)

tok = AutoTokenizer.from_pretrained(a.model)
# Document texts in index order (row i of the BM25 matrix = row i here), ~3.5 GB in memory
corpus = [pq.read_table(f, columns=["text"]).column("text")
          for f in json.load(open(os.path.join(a.data, "bm25", "corpus_files.json")))]
offsets = np.cumsum([0] + [len(c) for c in corpus])
W = sp.load_npz(os.path.join(a.data, "bm25", "weights.npz")).tocsr()
vocab = pickle.load(open(os.path.join(a.data, "bm25", "vocab.pkl"), "rb"))
docids = json.load(open(os.path.join(a.data, "bm25", "docids.json")))
STEM = Stemmer.Stemmer("english")
STEM_LOCK = threading.Lock()


def search(query):
    with STEM_LOCK:    # PyStemmer objects are not thread-safe
        terms = [vocab[t] for t in analyze(query, STEM) if t in vocab]
    if not terms:
        return []
    scores = np.asarray(W[terms].sum(axis=0)).ravel()
    top = np.argpartition(-scores, a.k)[:a.k]
    top = top[np.argsort(-scores[top])]
    hits = []
    for i in top:
        if scores[i] <= 0:
            break
        f = int(np.searchsorted(offsets, i, side="right")) - 1
        text = corpus[f][int(i - offsets[f])].as_py()
        ids = tok.encode(text[:8 * a.snippet_tokens], add_special_tokens=False)[:a.snippet_tokens]
        hits.append({"docid": docids[i], "score": round(float(scores[i]), 4), "snippet": tok.decode(ids)})
    return hits


def complete(prompt):
    body = json.dumps({"model": a.model, "prompt": prompt, "max_tokens": a.max_gen, "temperature": 0}).encode()
    req = urllib.request.Request(a.url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"


def run(q):
    path = os.path.join(a.out, "runs", f"{q['query_id']}.json")
    if os.path.exists(path):
        return
    t0 = time.time()
    messages = [{"role": "user", "content": PROMPT.format(Question=q["query"])}]
    steps, status, final, max_tokens = [], None, "", 0
    while status is None:
        prompt = tok.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True, tokenize=False)
        out, err = complete(prompt)
        if err:
            status = "overflow" if "maximum context length" in err else "error"
            final = err
            break
        text = out["choices"][0]["text"]
        max_tokens = max(max_tokens, out["usage"]["prompt_tokens"])
        messages.append({"role": "assistant", "content": text})
        calls = CALL.findall(text)
        if not calls:
            status, final = "completed", text
            break
        if len(steps) >= a.max_calls:
            status, final = "max_calls", text
            break
        results = []
        for c in calls:
            try:
                call = json.loads(c)
                query = call["arguments"]["query"]
                hits = search(query)
                steps.append({"query": query, "docids": [h["docid"] for h in hits],
                              "prompt_tokens": out["usage"]["prompt_tokens"]})
                results.append(json.dumps(hits, ensure_ascii=False, indent=2))
            except (ValueError, KeyError, TypeError) as e:
                steps.append({"query": None, "docids": [], "prompt_tokens": out["usage"]["prompt_tokens"],
                              "error": f"bad tool call: {e!r}"})
                results.append(f"Error: could not parse the tool call ({e!r}). Use "
                               '{"name": "search", "arguments": {"query": "..."}}.')
        for r in results:
            messages.append({"role": "tool", "content": r})
    rec = {"query_id": q["query_id"], "status": status, "final": final, "searches": len(steps), "steps": steps,
           "retrieved_docids": sorted({d for s in steps for d in s["docids"]}),
           "max_prompt_tokens": max_tokens,
           "seconds": round(time.time() - t0, 1), "messages": messages}
    json.dump(rec, open(path, "w"), ensure_ascii=False)
    print(f"{q['query_id']}: {status}, {len(steps)} searches, {rec['max_prompt_tokens']} tokens, {rec['seconds']}s",
          flush=True)


qs = [json.loads(l) for l in open(os.path.join(a.data, "queries.jsonl"))]
pick = sorted({round(i * (len(qs) - 1) / max(a.limit - 1, 1)) for i in range(min(a.limit, len(qs)))})
os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
print(f"{len(pick)} queries, {a.threads} threads, up to {a.max_calls} searches -> {a.out}", flush=True)
with ThreadPoolExecutor(a.threads) as ex:
    for f in [ex.submit(run, qs[i]) for i in pick]:
        f.result()
