"""Summarize data/log.jsonl: accuracy, tokens, cost, truncation, and whether the
tiers differ enough for a router to have something to learn.

Run:  python summarize_log.py
      python summarize_log.py --tiers allam,small,medium,large   # compare a candidate tier
                                                                 # (list tiers cheapest first)
"""
import argparse
import json
import os
import statistics as st
from collections import defaultdict

import config

TPD_LIMIT = 200_000  # free-plan tokens per day per model (from the Groq limits page)

ap = argparse.ArgumentParser()
ap.add_argument("--tiers", default=None, help="comma-separated, cheapest first (default: config.TIERS)")
args = ap.parse_args()

queries = {}
for l in open(config.QUERIES_PATH, encoding="utf-8"):
    r = json.loads(l)
    queries[r["id"]] = r
rows = [json.loads(l) for l in open(config.LOG_PATH, encoding="utf-8")]
tiers = args.tiers.split(",") if args.tiers else list(config.TIERS)
unknown = [t for t in tiers if t not in config.ALL_TIERS]
if unknown:
    raise SystemExit(f"unknown tier(s) {unknown}; choose from {list(config.ALL_TIERS)}")

by_tier = defaultdict(dict)
for r in rows:
    by_tier[r["tier"]][r["id"]] = r

print("calls logged per tier:", {t: len(by_tier[t]) for t in tiers})
complete = [i for i in queries if all(i in by_tier[t] for t in tiers)]
print(f"queries with ALL tiers logged: {len(complete)} (only these are usable for training/evaluation)\n")
if not complete:
    raise SystemExit("Nothing complete yet.")

print(f"{'tier':8s} {'acc':>6s} {'avg tokens':>11s} {'avg cost $':>11s} {'truncated':>10s} {'median latency s':>17s}")
for t in tiers:
    rs = [by_tier[t][i] for i in complete]
    acc = st.mean(r["quality"] for r in rs)
    toks = st.mean(r["prompt_tokens"] + r["completion_tokens"] for r in rs)
    cost = st.mean(r["cost"] for r in rs)
    trunc = sum(r.get("finish_reason") == "length" for r in rs)
    lat = st.median(r["latency"] for r in rs)
    print(f"{t:8s} {acc:6.2f} {toks:11.0f} {cost:11.6f} {trunc:10d} {lat:17.1f}")

print("\naccuracy by source:")
srcs = sorted({queries[i]["source"] for i in complete})
print(f"  {'source':14s} {'n':>4s} " + " ".join(f"{t:>8s}" for t in tiers))
for s in srcs:
    ids = [i for i in complete if queries[i]["source"] == s]
    print(f"  {s:14s} {len(ids):4d} " + " ".join(f"{st.mean(by_tier[t][i]['quality'] for i in ids):8.2f}" for t in tiers))

# Does the router have anything to learn?
small, big = tiers[0], tiers[-1]
cheapest_ok = {i: next((t for t in tiers if by_tier[t][i]["quality"] == 1.0), None) for i in complete}
n = len(complete)
print(f"\nheadroom for a router (out of {n} queries):")
for t in tiers:
    print(f"  cheapest tier that gets it right = {t}: {sum(v == t for v in cheapest_ok.values())}")
print(f"  no tier gets it right: {sum(v is None for v in cheapest_ok.values())}")
print("  (a router has the most to gain when the cheapest-correct tier varies from query to query)")
none_ids = [i for i, v in cheapest_ok.items() if v is None]
if none_ids:
    print("  queries no tier got right (open them: wrong model answer, or a gold/scorer problem?):", none_ids[:10], f"... +{len(none_ids) - 10} more" if len(none_ids) > 10 else "")
trunc = [(t, i) for t in tiers for i in complete if by_tier[t][i].get("finish_reason") == "length"]
if trunc:
    print(f"  answers cut off by the token limit: {len(trunc)} (first 10 shown) (tier, id):", trunc[:10])

# How long will the full run take on the free plan?
total = len(queries)
print(f"\nprojected days to log all {total} queries (tokens/day limit {TPD_LIMIT:,} per model):")
for t in tiers:
    rs = [by_tier[t][i] for i in complete]
    toks = st.mean(r["prompt_tokens"] + r["completion_tokens"] for r in rs)
    print(f"  {t:8s} ~{total * toks / TPD_LIMIT:.1f} days at {toks:.0f} tokens/call (tiers run in parallel)")