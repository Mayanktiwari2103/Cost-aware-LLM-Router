#!/usr/bin/env python3
"""
symptoms.py  --  Step A of the cascading experiment.

THE QUESTION THIS ANSWERS
-------------------------
In a real deployment we never have the correct answer sitting next to the
question. So a cascade cannot ask "was this wrong?". It can only ask
"does this LOOK broken?".

This script measures how good that second question is, using the log we
already paid for. No API calls.

THE TWO SIGNS IT LOOKS FOR
--------------------------
1. ran_out      : the model spent its whole token budget thinking and came
                  back with nothing. Visible in the log as finish_reason
                  == "length", or an empty reply.
2. unparseable  : the answer cannot be read at all --
                    * no "Answer:" line anywhere, or
                    * nothing after it, or
                    * no A-E letter where a letter was needed (mcq), or
                    * no number where a number was needed (numeric), or
                    * no code block with a def/class in it (code).

The third sign -- code failing its own visible asserts -- is NOT here.
test_check.py already measures that, and it needs to run code, which is slow.
Keeping it separate also keeps its "MBPP's visible tests are the grading
tests" caveat clearly flagged.

WHAT IT REPORTS
---------------
For each sign, per tier and per source:
  fires      how often the sign shows up
  precision  of the answers it flagged, how many really were wrong
  recall     of all the wrong answers, how many carry at least one sign

RECALL IS THE NUMBER THAT MATTERS. It is the ceiling on how much cascading
can possibly help: a wrong answer with no visible sign can never be rescued.

A BUILT-IN SELF-CHECK
---------------------
If a row is flagged "unparseable" but the scorer gave it 1.0, then this
script's parser disagrees with scoring.py -- that is a bug in THIS file,
not a finding. Those rows are printed at the end as DISAGREEMENTS and
should be zero.

FILES
-----
Reads : data/queries.jsonl, data/log.jsonl, data/excluded_ids.json (optional)
Writes: results/symptoms.json
Run   : python symptoms.py
"""

import json
import os
import re
from collections import defaultdict

QUERIES_PATH  = os.path.join("data", "queries.jsonl")
LOG_PATH      = os.path.join("data", "log.jsonl")
EXCLUDED_PATH = os.path.join("data", "excluded_ids.json")
OUT_PATH      = os.path.join("results", "symptoms.json")

# The three real tiers. Archived rows (e.g. the old "qwen" large) are ignored.
TIERS = ("small", "medium", "large")

MARKER = "answer:"
MCQ_RE  = re.compile(r"\b([A-E])\b")
NUM_RE  = re.compile(r"-?\$?\d[\d,]*\.?\d*")
CODE_RE = re.compile(r"```(?:[a-zA-Z]*)\s*(.*?)```", re.S)


# ---------------------------------------------------------------- loading

def read_jsonl(path):
    """Read a .jsonl file (one JSON object per line) into a list."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_excluded():
    """The 6 query ids with verified-bad gold labels, from Step 5."""
    if not os.path.exists(EXCLUDED_PATH):
        return set()
    with open(EXCLUDED_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    # tolerate either a bare list or {"excluded_ids": [...]}
    if isinstance(data, dict):
        for key in ("excluded_ids", "ids", "excluded"):
            if key in data:
                return set(data[key])
        return set()
    return set(data)


# ---------------------------------------------------------------- the signs

def tail_after_marker(text):
    """
    Return whatever comes after the LAST 'Answer:' in the text.

    This mirrors scoring.py, which reads the text after the last marker.
    Returns None when there is no marker at all.
    """
    if not text:
        return None
    low = text.lower()
    i = low.rfind(MARKER)
    if i == -1:
        return None
    return text[i + len(MARKER):].strip()


def ran_out(row):
    """
    Sign 1: the model hit its token ceiling, or returned nothing at all.
    Both are visible at run time without any answer key.
    """
    if row.get("finish_reason") == "length":
        return True
    resp = row.get("response")
    return resp is None or not str(resp).strip()


def unparseable(response, kind):
    """
    Sign 2: the answer cannot be read.

    Returns (is_unparseable, reason). Deliberately CONSERVATIVE -- it only
    says yes when there is clearly nothing to extract. Being lenient keeps
    precision high, which is what a cascade needs: we would rather miss a
    broken answer than escalate a good one.
    """
    if response is None or not str(response).strip():
        return True, "empty reply"

    text = str(response)

    if kind == "code":
        blocks = CODE_RE.findall(text)
        if not blocks:
            return True, "no code block"
        if not any(("def " in b or "class " in b) for b in blocks):
            return True, "code block has no def/class"
        return False, ""

    tail = tail_after_marker(text)
    if tail is None:
        return True, "no Answer: line"
    if not tail:
        return True, "nothing after Answer:"

    if kind == "mcq" and not MCQ_RE.search(tail):
        return True, "no A-E letter after Answer:"
    if kind == "numeric" and not NUM_RE.search(tail):
        return True, "no number after Answer:"

    # kind == "qa": any non-empty text after the marker is something we can
    # hand to the alias matcher, so it counts as parseable.
    return False, ""


# ---------------------------------------------------------------- main

def main():
    queries = {q["id"]: q for q in read_jsonl(QUERIES_PATH)}
    log     = read_jsonl(LOG_PATH)
    excluded = load_excluded()

    # Keep only queries that have all three tiers logged -- the same rule the
    # simulator uses, so these counts line up with every other result.
    seen = defaultdict(set)
    for row in log:
        if row.get("tier") in TIERS:
            seen[row["id"]].add(row["tier"])
    usable = {qid for qid, tiers in seen.items()
              if len(tiers) == 3 and qid not in excluded and qid in queries}

    # tally[(source, tier)] -> counters
    def blank():
        return {"n": 0, "wrong": 0,
                "ran_out": 0, "ran_out_wrong": 0,
                "unparse": 0, "unparse_wrong": 0,
                "either": 0, "either_wrong": 0}

    by_source_tier = defaultdict(blank)
    by_tier        = defaultdict(blank)
    reasons        = defaultdict(lambda: defaultdict(int))
    disagreements  = []

    for row in log:
        tier = row.get("tier")
        qid  = row.get("id")
        if tier not in TIERS or qid not in usable:
            continue

        q      = queries[qid]
        source = q.get("source", "?")
        kind   = q.get("kind", "?")
        wrong  = float(row.get("quality", 0.0)) < 1.0

        r_out            = ran_out(row)
        u_bad, u_reason  = unparseable(row.get("response"), kind)
        either           = r_out or u_bad

        for bucket in (by_source_tier[(source, tier)], by_tier[tier]):
            bucket["n"] += 1
            bucket["wrong"] += int(wrong)
            bucket["ran_out"] += int(r_out)
            bucket["ran_out_wrong"] += int(r_out and wrong)
            bucket["unparse"] += int(u_bad)
            bucket["unparse_wrong"] += int(u_bad and wrong)
            bucket["either"] += int(either)
            bucket["either_wrong"] += int(either and wrong)

        if u_bad:
            reasons[tier][u_reason] += 1
            if not wrong:
                # Parser says unreadable but the scorer gave full marks:
                # this file is wrong, not the data.
                disagreements.append({
                    "id": qid, "tier": tier, "kind": kind,
                    "reason": u_reason,
                    "response_tail": str(row.get("response"))[-200:],
                })

    # -------------------------------------------------------- printing

    def pct(a, b):
        return "  -  " if b == 0 else f"{100.0 * a / b:5.1f}%"

    print(f"\nUsable queries (all 3 tiers logged, exclusions removed): {len(usable)}")
    print(f"Log rows counted: {sum(b['n'] for b in by_tier.values())}\n")

    print("PER TIER")
    print(f"{'tier':<8}{'n':>6}{'wrong':>7}{'ran_out':>9}{'unparse':>9}"
          f"{'caught':>8}{'precision':>11}{'recall':>9}")
    for tier in TIERS:
        b = by_tier.get(tier)
        if not b or b["n"] == 0:
            continue
        print(f"{tier:<8}{b['n']:>6}{b['wrong']:>7}{b['ran_out']:>9}"
              f"{b['unparse']:>9}{b['either']:>8}"
              f"{pct(b['either_wrong'], b['either']):>11}"
              f"{pct(b['either_wrong'], b['wrong']):>9}")

    print("\n  precision = of the answers we flagged, how many were really wrong")
    print("  recall    = of all wrong answers, how many we flagged")
    print("              (recall is the ceiling on what cascading can rescue)\n")

    print("PER SOURCE AND TIER")
    print(f"{'source':<16}{'tier':<8}{'n':>5}{'wrong':>7}{'ran_out':>9}"
          f"{'unparse':>9}{'recall':>9}")
    for source in sorted({s for s, _ in by_source_tier}):
        for tier in TIERS:
            b = by_source_tier.get((source, tier))
            if not b or b["n"] == 0:
                continue
            print(f"{source:<16}{tier:<8}{b['n']:>5}{b['wrong']:>7}"
                  f"{b['ran_out']:>9}{b['unparse']:>9}"
                  f"{pct(b['either_wrong'], b['wrong']):>9}")

    print("\nWHY ANSWERS WERE UNPARSEABLE")
    for tier in TIERS:
        if reasons.get(tier):
            items = ", ".join(f"{r} x{c}" for r, c in
                              sorted(reasons[tier].items(), key=lambda kv: -kv[1]))
            print(f"  {tier:<8}{items}")

    print(f"\nDISAGREEMENTS (should be 0): {len(disagreements)}")
    if disagreements:
        print("  These scored 1.0 but this script called them unreadable,")
        print("  so the parser in symptoms.py needs fixing. First few:")
        for d in disagreements[:5]:
            print(f"   - {d['id']} {d['tier']} ({d['kind']}): {d['reason']}")
            print(f"     ...{d['response_tail']!r}")

    # -------------------------------------------------------- saving

    os.makedirs("results", exist_ok=True)
    out = {
        "usable_queries": len(usable),
        "per_tier": {t: dict(by_tier[t]) for t in TIERS if by_tier.get(t)},
        "per_source_tier": {f"{s}|{t}": dict(v)
                            for (s, t), v in sorted(by_source_tier.items())},
        "unparseable_reasons": {t: dict(r) for t, r in reasons.items()},
        "disagreements": disagreements,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()