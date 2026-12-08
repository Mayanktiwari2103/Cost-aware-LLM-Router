"""How often does strict grading mark a model wrong when it really picked the right option?

Read-only: it changes no files and makes no API calls. It looks at multiple-choice answers
that were graded WRONG and checks whether a more forgiving reader would have found the
correct letter, in two ways:
  1. option text:   the 'Answer:' line names the option's words (e.g. 'Answer: Bauxite')
                    instead of its letter
  2. leading letter: the reply starts with the letter (e.g. 'C. bauxite ...') but the
                    'Answer:' line has no letter
Run:  python format_slips.py
"""
import collections
import json
import os
import re

import config
import scoring


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


queries = {q["id"]: q for q in read_jsonl(config.QUERIES_PATH)}
log = read_jsonl(config.LOG_PATH)
excl_path = os.path.join(config.DATA_DIR, "excluded_ids.json")
excluded = set(json.load(open(excl_path, encoding="utf-8"))) if os.path.exists(excl_path) else set()


def options(prompt):
    """{'A': 'quartz', 'B': 'galena', ...} read from the question text."""
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^([A-E])\. (.+)$", prompt, re.M)}


def lenient_letter(q, response):
    """Return (letter, how) if a forgiving reader finds a letter, else (None, why)."""
    ans = scoring._final_answer_text(response)
    if not ans:
        return None, "no 'Answer:' line"
    norm = scoring._normalize(ans)
    for letter, text in options(q["prompt"]).items():
        if norm and norm == scoring._normalize(text):
            return letter, "option text"
    m = re.match(r"\s*\(?([A-E])[\.\):]", response or "")
    if m:
        return m.group(1), "leading letter"
    return None, "no letter found"


stats = collections.defaultdict(lambda: collections.Counter())
examples = collections.defaultdict(list)
for r in log:
    q = queries.get(r["id"])
    if not q or q["kind"] != "mcq" or r["id"] in excluded or r["tier"] not in config.TIERS:
        continue
    s = stats[r["tier"]]
    s["mcq rows"] += 1
    if r["quality"] == 1.0:
        s["correct (strict)"] += 1
        continue
    if r.get("finish_reason") == "length":
        s["wrong: cut off"] += 1
        continue
    letter, how = lenient_letter(q, r["response"])
    if letter == q["gold"]:
        s[f"wrong but right option ({how})"] += 1
        examples[r["tier"]].append(r["id"])
    else:
        s["wrong: really wrong or no letter"] += 1

print("Multiple-choice answers graded wrong, and whether the model actually picked the right option\n")
for tier in config.TIERS:
    s = stats[tier]
    n = s["mcq rows"] or 1
    slips = sum(v for k, v in s.items() if k.startswith("wrong but right option"))
    print(f"[{tier}] {s['mcq rows']} multiple-choice answers")
    for k, v in s.items():
        if k != "mcq rows":
            print(f"    {k:42s} {v}")
    strict = s["correct (strict)"] / n
    lenient = (s["correct (strict)"] + slips) / n
    print(f"    accuracy strict {strict:.3f}  ->  forgiving {lenient:.3f}   (+{lenient - strict:.3f})")
    if examples[tier]:
        print(f"    examples: {examples[tier][:5]}")
    print()