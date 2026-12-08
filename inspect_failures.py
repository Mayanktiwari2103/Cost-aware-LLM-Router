"""Show WHY queries failed: a wrong model answer, a cut-off answer, or a scorer/gold problem?

Usage:
  python inspect_failures.py --unsolved        # queries that no tier got right
  python inspect_failures.py mbpp large        # failures of one tier on one source
  python inspect_failures.py mbpp              # failures of every tier on one source
"""
import json
import sys

import config
import scoring

queries = {}
for l in open(config.QUERIES_PATH, encoding="utf-8"):
    r = json.loads(l)
    queries[r["id"]] = r
log = {}
for l in open(config.LOG_PATH, encoding="utf-8"):
    r = json.loads(l)
    log[(r["id"], r["tier"])] = r
tiers = list(config.TIERS)


def explain(q, r):
    if r["quality"] == 1.0:
        return "correct"
    if r.get("finish_reason") == "length":
        return "CUT OFF by the token limit"
    if q["kind"] == "code":
        return "code failed: " + scoring.run_code(r["response"], q["gold"], timeout=config.CODE_TIMEOUT_SECONDS)[1]
    ans = scoring._final_answer_text(r["response"])
    gold = q["gold"] if q["kind"] != "qa" else q["gold"][:5]
    if not ans:
        return f"no 'Answer:' line in the reply (gold: {gold})"
    return f"answered {ans!r} but gold is {gold}"


def show(q, which):
    print(f"\n=== {q['id']}  ({q['source']}) ===")
    print(q["prompt"][:300].replace("\n", " ") + ("..." if len(q["prompt"]) > 300 else ""))
    for t in which:
        r = log.get((q["id"], t))
        if r:
            print(f"  [{t:6s}] {explain(q, r)}")
            if r["quality"] != 1.0:
                print(f"           reply ends: ...{r['response'][-150:]!r}")


args = sys.argv[1:]
if args[:1] == ["--unsolved"]:
    ids = [i for i in queries if all((i, t) in log for t in tiers) and all(log[(i, t)]["quality"] == 0.0 for t in tiers)]
    print(f"{len(ids)} queries no tier got right")
    for i in ids:
        show(queries[i], tiers)
elif args:
    source = args[0]
    which = [args[1]] if len(args) > 1 else tiers
    n = 0
    for i, q in queries.items():
        if q["source"] == source and any(log.get((i, t), {}).get("quality") == 0.0 for t in which):
            show(q, which)
            n += 1
    print(f"\n{n} queries in {source} with at least one failure among {which}")
else:
    raise SystemExit(__doc__)