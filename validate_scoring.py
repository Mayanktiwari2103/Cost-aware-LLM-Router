"""Step 2: check that the scorers grade correctly on the REAL dataset.

Part A (offline): feed each row's own gold answer through the scorer (expect 100%),
          and a deliberately wrong answer (expect 0%, i.e. no false positives).
Part B (needs internet + `datasets`): run MBPP's official reference solutions through
          the code scorer (expect ~100%) and a stub that returns nothing (expect 0%).

Run:  python validate_scoring.py            (or: python validate_scoring.py path\\to\\queries.jsonl)
"""
import json
import os
import sys
from collections import defaultdict

import scoring

HERE = os.path.dirname(os.path.abspath(__file__))


def gold_response(r):
    k, g = r["kind"], r["gold"]
    if k == "mcq":
        return f"Brief reasoning.\nAnswer: {g}"
    if k == "numeric":
        return f"Working it out step by step.\nAnswer: {g}"
    if k == "qa":
        return f"Answer: {g[0]}"


def wrong_response(r):
    k, g = r["kind"], r["gold"]
    if k == "mcq":
        return "Answer: " + next(l for l in "ABCD" if l != g)
    if k == "numeric":
        try:
            return f"Answer: {float(g) + 1}"
        except ValueError:
            return "Answer: 123456789"
    if k == "qa":
        return "Answer: zzqx"


def part_a(rows):
    stats = defaultdict(lambda: [0, 0, 0])  # total, positives correct, false positives
    failures = []
    for r in rows:
        if r["kind"] == "code":
            continue
        s = stats[r["source"]]
        s[0] += 1
        if scoring.score(r["kind"], gold_response(r), r["gold"]) == 1.0:
            s[1] += 1
        else:
            failures.append(r["id"])
        if scoring.score(r["kind"], wrong_response(r), r["gold"]) == 1.0:
            s[2] += 1
    print("PART A: gold answers through the scorers")
    print(f"  {'source':14s} {'rows':>5s} {'gold scored 1.0':>16s} {'wrong scored 1.0':>17s}")
    for src, (n, ok, fp) in sorted(stats.items()):
        print(f"  {src:14s} {n:5d} {ok:10d}/{n:<5d} {fp:11d}/{n:<5d}")
    if failures:
        print("  gold answers that did NOT score 1.0 (first 10):", failures[:10])
    return not failures and all(v[2] == 0 for v in stats.values())


def part_b(raw_rows, make_gold):
    ok, reasons, fails = 0, defaultdict(int), []
    stub_fp = 0
    stub = "```python\ndef _unused():\n    return None\n```"
    for r in raw_rows:
        gold = make_gold(r)
        s, why = scoring.run_code(f"```python\n{r['code']}\n```", gold, timeout=10)
        ok += s == 1.0
        if s != 1.0:
            reasons[why.split(":")[0]] += 1
            fails.append((r.get("task_id"), why))
        stub_fp += scoring.score_code(stub, gold) == 1.0
    n = len(raw_rows)
    print("\nPART B: MBPP reference solutions through the code scorer")
    print(f"  reference solutions passing: {ok}/{n}")
    print(f"  empty stub passing (should be 0): {stub_fp}/{n}")
    if fails:
        print("  failure reasons:", dict(reasons))
        for tid, why in fails[:8]:
            print(f"    task {tid}: {why}")
    return stub_fp == 0 and ok >= 0.97 * n


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "queries.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    a_ok = part_a(rows)

    try:
        from datasets import load_dataset
        import extend_dataset as E
        ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
        raw = E.sample(ds, E.N_MBPP, "mbpp")  # the same 150 tasks that are in your file
        b_ok = part_b(raw, lambda r: E.make_mbpp(r)["gold"])
    except Exception as e:  # no internet, etc.
        print(f"\nPART B skipped: {type(e).__name__}: {e}")
        b_ok = None

    print("\nRESULT: Part A " + ("OK" if a_ok else "NEEDS ATTENTION")
          + " | Part B " + ("OK" if b_ok else "skipped" if b_ok is None else "NEEDS ATTENTION"))


if __name__ == "__main__":
    main()