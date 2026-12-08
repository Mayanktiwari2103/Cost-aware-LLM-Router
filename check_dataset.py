"""Read data/queries.jsonl and verify the extended dataset. No internet needed.

Run:  python check_dataset.py            (or: python check_dataset.py path\\to\\queries.jsonl)
"""
import json
import os
import sys
from collections import Counter

here = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "data", "queries.jsonl")

rows = [json.loads(l) for l in open(path, encoding="utf-8")]
print(f"file: {path}")
print(f"total queries: {len(rows)}  |  unique ids: {len({r['id'] for r in rows})}\n")

counts = Counter((r["split"], r["source"]) for r in rows)
print(f"{'split':8s} {'source':14s} {'kind':8s} count")
kinds = {(r["split"], r["source"]): r["kind"] for r in rows}
for (split, src), c in sorted(counts.items()):
    print(f"{split:8s} {src:14s} {kinds[(split, src)]:8s} {c}")

problems = []
need = {"id", "source", "domain", "kind", "prompt", "gold", "split"}
for r in rows:
    if not need <= r.keys():
        problems.append(f"{r.get('id')}: missing fields {need - r.keys()}")
    elif not r["prompt"].strip():
        problems.append(f"{r['id']}: empty prompt")
    elif r["kind"] == "code" and not (isinstance(r["gold"], dict) and r["gold"].get("tests")):
        problems.append(f"{r['id']}: code row without tests")
    elif r["kind"] == "qa" and not (isinstance(r["gold"], list) and r["gold"]):
        problems.append(f"{r['id']}: qa row without answers")
    elif r["kind"] == "mcq" and r["gold"] not in list("ABCDE"):
        problems.append(f"{r['id']}: bad mcq gold {r['gold']!r}")

print("\nsplit totals:", dict(Counter(r["split"] for r in rows)))
print("\nproblems found:", len(problems))
for p in problems[:10]:
    print("  ", p)
print("\nAll checks passed." if not problems else "\nFix the problems above before moving on.")