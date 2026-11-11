"""M3: accuracy per request index for each m3_scbench_snapkv.py output file.
    python m3_summarize.py results/m3/*.jsonl
Request 0 is the one SnapKV saw while compressing (query_aware mode); SCBench's finding is that later
requests drop. Substring hits are only meaningful for kv, prefix_suffix, vt and repoqa.
"""
import collections
import json
import sys

print(f"{'file':<72} {'rows':>4}  acc by request (0, 1, 2, ...)   mean")
for path in sys.argv[1:]:
    by_turn = collections.defaultdict(list)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            by_turn[r["turn"]].append(r["hit"])
    if not by_turn:
        continue
    accs = [sum(v) / len(v) for _, v in sorted(by_turn.items())]
    hits = [h for v in by_turn.values() for h in v]
    print(f"{path.split('/')[-1]:<72} {len(by_turn[0]):>4}  "
          + " ".join(f"{x:.2f}" for x in accs) + f"   {sum(hits) / len(hits):.3f}")
