"""M5: turn-aware block eviction (ours), plugged into the M6 server: m6_kvpress_server.py --press turn_aware.

Rule (proposal, sec. 5): an agent's history is mostly long tool output that is rarely needed again, while the
instructions and the recent turns matter. So old tool outputs go first, and they go in whole 16-token blocks: vLLM
frees memory only in whole blocks, so a block-level rule frees real memory, where token-level eviction (SnapKV)
leaves every block partly used (the server's "paged" column measures exactly this).

How it decides. After each prefill that has to compress, the server calls select() once per layer, with the chat
split into messages (ctx.segments: kind = system / user / assistant / tool, turn = index of the user query). Every
message gets a tier. A block takes the highest tier of the tokens it holds, so a block shared with a more important
message is kept as long as that message. Blocks are evicted lowest tier first, oldest first, until exactly
ctx.n_keep cache slots are left. Tiers, evicted first to last ("old" = before the last M5_RECENT_TURNS turns):

    0  tool outputs, old turns
    1  assistant messages (tool calls, replies), old turns
    2  tool outputs, recent turns
    3  user queries, old turns        (+ the first M5_STUB_BLOCKS blocks of every tool output, if set)
    4  assistant messages, recent turns
    5  system prompt (instructions + tool definitions)
    6  user queries, recent turns
    -  the protected tail (positions >= ctx.protect_from) and, in the server's budget mode, the shared system prompt
       (positions < ctx.protect_head): never evicted

Old user queries rank above tool outputs: they are a few dozen tokens each but name the files and objects that later
turns refer to ("move it"). The first BFCL probe (2x, global target) lost the turn-0 query and then used a wrong file.

The target is the server's (global ratio, or a per-session budget), so turn-aware is compared with SnapKV and
StreamingLLM at the same cache size. While old tool outputs suffice, only tier 0 is touched; under a tight target
the rule has to reach recent turns or the system prompt, and the per-step "m5" log line says when.

Exactly n_keep slots: whole blocks are dropped in order, and the remainder (< 16 tokens) comes from the next block in
line, which is then the first to go at the next step, so the rule leaves at most one block partly used. The choice
depends only on token positions and message boundaries, so it is the same in every layer and KV head: the dropped
tokens free the same vLLM blocks in all 36 layers.

Settings (environment variables, read once and printed to the server log):
    M5_RECENT_TURNS  turns counted as recent (default 1 = the current user query and its steps)
    M5_STUB_BLOCKS   leading blocks of each tool output kept like a user query (default 0)
m6_bfcl.sbatch names its result folder by press and ratio only: a run with other settings needs its own folder, or
BFCL skips the tasks already there.

Self-test (CPU, no model, a few seconds):  python m5_turn_aware.py
"""
import json
import math
import os

import torch

PROTECTED = 99
BIG = 1 << 24                       # sort key = tier * BIG + position (positions stay below 40,960)
TIERS = ["old_tool", "old_assistant", "recent_tool", "old_user_or_stub", "recent_assistant", "system", "recent_user"]
STUB_TIER = TIERS.index("old_user_or_stub")


class TurnAwarePolicy:
    def __init__(self, recent_turns=None, stub_blocks=None, verbose=True):
        self.recent = int(os.environ.get("M5_RECENT_TURNS", 1)) if recent_turns is None else recent_turns
        self.stub = int(os.environ.get("M5_STUB_BLOCKS", 0)) if stub_blocks is None else stub_blocks
        self.verbose = verbose
        self._memo = None           # the choice made for layer 0, reused for layers 1..35 of the same prefill
        if verbose:
            print(f"m5 turn_aware: recent_turns={self.recent} stub_blocks={self.stub}", flush=True)

    def tier(self, seg, current):
        old = seg["turn"] >= 0 and current - seg["turn"] >= self.recent
        kind = seg["kind"]
        if kind == "tool":
            return 0 if old else 2
        if kind == "assistant":
            return 1 if old else 4
        if kind == "user":
            return 3 if old else 6
        if kind == "system":
            return 5
        return PROTECTED            # the generation prompt at the end

    def keep_indices(self, p, ctx):
        """p: (L,) original positions of the cache slots, ascending. Returns ((n_keep,) slot indices, stats)."""
        dev, segs = p.device, ctx.segments or [{"start": 0, "kind": "system", "turn": -1}]   # no messages: all system
        current = max((s["turn"] for s in segs), default=0)
        starts = torch.tensor([s["start"] for s in segs], device=dev)
        seg_tier = torch.tensor([self.tier(s, current) for s in segs], device=dev)
        seg_tool = torch.tensor([s["kind"] == "tool" for s in segs], device=dev)

        si = torch.searchsorted(starts, p, right=True) - 1           # message holding each slot (-1: before the first)
        found, sic = si >= 0, si.clamp(min=0)
        tier = torch.where(found, seg_tier[sic], torch.full_like(p, 5))
        if self.stub:
            stub = found & seg_tool[sic] & (p - starts[sic] < self.stub * ctx.block)
            tier = torch.where(stub, tier.clamp(min=STUB_TIER), tier)
        protected = (p >= ctx.protect_from) | (p < getattr(ctx, "protect_head", 0))
        tier = torch.where(protected, torch.full_like(tier, PROTECTED), tier)

        # A block is as important as its most important token; within a tier, older blocks go first.
        blk = torch.div(p, ctx.block, rounding_mode="floor")
        ub, inv = torch.unique(blk, return_inverse=True)
        btier = torch.full((ub.numel(),), -1, dtype=tier.dtype, device=dev).scatter_reduce(0, inv, tier, reduce="amax")
        key = btier[inv] * BIG + p

        n_drop = p.numel() - ctx.n_keep
        cand = (tier != PROTECTED).nonzero().squeeze(1)
        if n_drop > cand.numel():
            raise RuntimeError(f"turn_aware: asked to drop {n_drop} slots, only {cand.numel()} are not protected")
        drop = cand[key[cand].argsort()][:max(n_drop, 0)]
        mask = torch.ones_like(p, dtype=torch.bool)
        mask[drop] = False
        keep = mask.nonzero().squeeze(1)

        dropped = torch.bincount(tier[drop], minlength=len(TIERS))[:len(TIERS)].tolist() if n_drop > 0 else [0] * 7
        stats = {"n_total": ctx.n_total, "cache_len": int(p.numel()), "n_keep": ctx.n_keep,
                 "dropped": dict(zip(TIERS, dropped)),
                 "deepest": TIERS[max(i for i, d in enumerate(dropped) if d)] if n_drop > 0 else None}
        return keep, stats

    def select(self, module, hidden_states, keys, values, kwargs, pos, ctx):
        p = pos[0]
        m = self._memo
        if m is not None and m[0] == (ctx.n_total, ctx.n_keep) and torch.equal(m[1], p):
            keep = m[2]
        else:
            if not bool((pos == p).all()):
                raise RuntimeError("turn_aware needs the same positions in every KV head "
                                   "(was this cache compressed by another press?)")
            keep, stats = self.keep_indices(p, ctx)
            self._memo = ((ctx.n_total, ctx.n_keep), p.clone(), keep)
            if self.verbose:
                print(json.dumps({"m5": stats}), flush=True)
        return keep.unsqueeze(0).expand(pos.shape[0], -1)


# ---------------------------------------------------------------- self-test: python m5_turn_aware.py (CPU, no model)
if __name__ == "__main__":
    class Ctx:
        pass

    def history(parts):
        """parts: [(n_tokens, kind, turn)] -> (segments as m6_kvpress_server.segments() gives them, total tokens)."""
        segs, start = [], 0
        for n, kind, turn in parts:
            role = {"tool": "user", "generation_prompt": "assistant"}.get(kind, kind)
            segs.append({"start": start, "end": start + n, "role": role, "kind": kind, "turn": turn})
            start += n
        return segs, start

    def make_ctx(segs, n_total, ratio=0.0, block=16, protect_tail=64, budget=0):
        c = Ctx()
        c.n_total, c.block, c.segments, c.layer = n_total, block, segs, 0
        c.protect_from = max(n_total - protect_tail, 0)
        if budget:      # as the server computes it, in budget mode and with the global ratio
            c.protect_head = min(segs[0]["end"] if segs[0]["kind"] == "system" else 0, c.protect_from)
            c.n_keep = min(n_total, c.protect_head + max(budget, n_total - c.protect_from))
        else:
            c.protect_head = 0
            c.n_keep = max(math.ceil((1 - ratio) * n_total), n_total - c.protect_from)
        return c

    def check(pol, p, c, label):
        keep, st = pol.keep_indices(p, c)
        assert keep.numel() == c.n_keep, "wrong number of slots kept"
        assert bool((keep[1:] > keep[:-1]).all()), "kept slots not ascending"
        kept_pos = p[keep]
        assert bool(torch.isin(p[(p >= c.protect_from) | (p < c.protect_head)], kept_pos).all()), \
            "a protected slot was dropped"
        blk, kept = p // c.block, torch.zeros_like(p, dtype=torch.bool)
        kept[keep] = True
        partial = sum(1 for b in blk.unique() if kept[blk == b].any() and not kept[blk == b].all())
        assert partial <= 1, f"{partial} blocks left partly used"
        print(f"{label:28s} kept {c.n_keep:5d}/{p.numel():5d}  partly used blocks {partial}  dropped {st['dropped']}")
        return keep, st

    pol = TurnAwarePolicy(verbose=False)
    turns01 = [(600, "system", -1),
               (50, "user", 0), (40, "assistant", 0), (3000, "tool", 0), (40, "assistant", 0), (2000, "tool", 0),
               (50, "user", 1), (40, "assistant", 1), (4000, "tool", 1)]
    turn2 = [(50, "user", 2), (40, "assistant", 2), (1500, "tool", 2)]
    segs, n = history(turns01 + turn2 + [(9, "generation_prompt", 2)])
    p = torch.arange(n)

    # 1. fresh 11,419-token history: 2x and 4x take only old tool outputs (9,000 tokens); 8x has to go further
    for r in (0.5, 0.75):
        _, st = check(pol, p, make_ctx(segs, n, r), f"step 1, ratio {r}")
        assert st["deepest"] == "old_tool"
    # 8x: old tool outputs and assistant messages go, then the oldest blocks of the current turn's tool output; never
    # the old queries, the system prompt or the current query (a few old-tool tokens stay: they share a block with
    # a query)
    _, st = check(pol, p, make_ctx(segs, n, 0.875), "step 1, ratio 0.875")
    d = st["dropped"]
    assert st["deepest"] == "recent_tool" and d["old_user_or_stub"] == d["system"] == d["recent_user"] == 0

    # budget mode: the system prompt is shared and never evicted, even when the budget is tighter than 8x
    for b in (5000, 1500):
        _, st = check(pol, p, make_ctx(segs, n, budget=b), f"step 1, budget {b}")
        assert st["dropped"]["system"] == 0

    # 2. next step on the already compressed cache (2x): the old generation prompt is cropped, two new messages arrive
    keep, _ = pol.keep_indices(p, make_ctx(segs, n, 0.5))
    segs2, n2 = history(turns01 + turn2 + [(40, "assistant", 2), (800, "tool", 2), (9, "generation_prompt", 2)])
    kept_pos = p[keep]
    p2 = torch.cat([kept_pos[kept_pos < n - 9], torch.arange(n - 9, n2)])
    _, st = check(pol, p2, make_ctx(segs2, n2, 0.5), "step 2, ratio 0.5")
    assert st["deepest"] == "old_tool"

    # 3. through select(): every head gets the same row, and layers 1..35 reuse layer 0's choice
    c = make_ctx(segs, n, 0.5)
    pos = p.expand(8, -1)
    rows = pol.select(None, None, None, None, None, pos, c)
    assert rows.shape == (8, c.n_keep) and bool((rows == rows[0]).all())
    first = pol._memo[2]
    pol.select(None, None, None, None, None, pos.clone(), c)          # "layer 1": same prefill, same positions
    assert pol._memo[2] is first, "layer 1 recomputed instead of reusing layer 0's choice"
    print("self-test OK")
