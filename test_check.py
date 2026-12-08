"""Step 14: "check the code with the question's own tests, escalate if they fail".

For a coding question, the app looks for `assert ...` lines VISIBLE in the question text.
If there are some, it runs them on the routed model's code BEFORE showing the answer.
If they fail (or the model ran out of tokens -- the Step 13 safety net), large is asked and
both calls are paid for. Questions without visible tests are unchanged.

  MBPP      the question lists its 3 tests -> check possible. CAVEAT: these are the SAME tests we
            grade with, so on MBPP "passes the check" == "graded correct"; the gain is an upper
            bound on what a real app would see. Report separately, never mixed into main results.
  HumanEval tests are hidden (only a docstring) -> no check, unchanged.
  others    not code -> unchanged.

The check results are computed by really running the visible asserts on every saved small /
medium answer (cached in results/test_check_cache.json).

Outputs results/test_check_results.json and results/test_check_run.log
  python test_check.py
"""
import json
import os
import re

import numpy as np

import config
from baselines import LARGE, RESULTS_DIR
from linucb import train
from retry import ran_out_table, mean_sd
from scoring import run_code
from simulator import TIERS, Table

LAMS = [0.1, 0.5, 1]
N_SEEDS = 20
SPLITS = ("id_test", "ood")
CACHE = os.path.join(RESULTS_DIR, "test_check_cache.json")
_ASSERT_RE = re.compile(r"^\s*(assert\s.+)$", re.M)


def visible_tests(question_text):
    """The assert lines a user can see in the question (empty list = no check possible)."""
    return [m.strip() for m in _ASSERT_RE.findall(question_text or "")]


def passes_visible_tests(question_text, answer):
    """None if the question shows no tests, else (passed, reason)."""
    tests = visible_tests(question_text)
    if not tests:
        return None
    score, reason = run_code(answer, {"tests": tests, "setup": ""}, timeout=config.CODE_TIMEOUT_SECONDS)
    return bool(score), reason


def check_table(t):
    """fails[row, tier] = True if the visible-test check FAILS (False if passed or no tests)."""
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    queries = {json.loads(l)["id"]: json.loads(l) for l in open(config.QUERIES_PATH, encoding="utf-8")}
    resp = {}
    for line in open(config.LOG_PATH, encoding="utf-8"):
        r = json.loads(line)
        if r["tier"] in TIERS:
            resp[(r["id"], r["tier"])] = r["response"]
    fails = np.zeros((len(t.ids), len(TIERS)), bool)
    checked = np.zeros(len(t.ids), bool)
    for i, qid in enumerate(t.ids):
        q = queries[qid]
        if q["kind"] != "code" or not visible_tests(q["prompt"]):
            continue
        checked[i] = True
        for k, tier in enumerate(TIERS[:2]):                 # large is never escalated
            key = f"{qid}|{tier}"
            if key not in cache:
                res = passes_visible_tests(q["prompt"], resp[(qid, tier)])
                cache[key] = bool(res[0])
            fails[i, k] = not cache[key]
    json.dump(cache, open(CACHE, "w"))
    return fails, checked


def score(t, escalate, arms, rows, lam):
    q = t.quality[rows, arms].astype(float)
    c = t.cost[rows, arms].copy()
    s = t.latency[rows, arms].copy()
    bad = escalate[rows, arms] & (arms != LARGE)
    q[bad] = t.quality[rows[bad], LARGE]
    c[bad] += t.cost[rows[bad], LARGE]
    s[bad] += t.latency[rows[bad], LARGE]
    return dict(reward=float((q - lam * c / t.cost_scale).mean()), accuracy=float(q.mean()),
                cost_vs_large=float(c.sum() / t.cost[rows, LARGE].sum()), seconds=float(s.mean()),
                escalated=float(bad.mean()))


def main():
    t = Table()
    out = ran_out_table(t)
    fails, checked = check_table(t)
    none = np.zeros_like(out)
    print(f"questions with visible tests: {checked.sum()} "
          f"({dict(zip(*np.unique(t.source[checked], return_counts=True)))})")
    agree = (~fails[checked, :2]) == t.quality[checked, :2].astype(bool)
    print(f"visible-test check agrees with the grade on {agree.mean():.1%} of small/medium answers "
          "(MBPP: same tests, so ~100% expected)")
    lin = json.load(open(os.path.join(RESULTS_DIR, "linucb_results.json")))
    policies = {"router": none, "router+retry": out, "router+retry+tests": out | fails}
    results = {}
    for lam in LAMS:
        cfg = lin[str(lam)]["config"]
        X = t.feature_sets[cfg["features"]]
        agents = [train(t, t.rows("train"), lam, cfg, s)[0].greedy() for s in range(N_SEEDS)]
        results[str(lam)] = {}
        for split in SPLITS + ("mbpp",):
            rows = t.rows("ood")[t.source[t.rows("ood")] == "mbpp"] if split == "mbpp" else t.rows(split)
            picks = [a(rows, X[rows]) for a in agents]
            res = {name: mean_sd([score(t, esc, p, rows, lam) for p in picks]) for name, esc in policies.items()}
            res["always-large"] = score(t, none, np.full(len(rows), LARGE), rows, lam)
            results[str(lam)][split] = res
            print(f"\n=== lambda={lam} {split} (n={len(rows)}) ===")
            for name, r in res.items():
                g = (lambda k: r[k][0]) if isinstance(r["reward"], list) else (lambda k: r[k])
                print(f"  {name:19s} score {g('reward'):6.3f} correct {g('accuracy'):6.1%} "
                      f"cost {g('cost_vs_large'):4.0%} time {g('seconds'):.2f}s escalated {g('escalated'):.1%}")
    json.dump(results, open(os.path.join(RESULTS_DIR, "test_check_results.json"), "w"), indent=1)
    print("\nsaved results/test_check_results.json")


if __name__ == "__main__":
    main()
