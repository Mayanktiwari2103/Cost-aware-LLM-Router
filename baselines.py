"""Step 4c: the baselines the LinUCB router must be compared against.

None of these learn from bandit feedback. They are the "simple answers" a reviewer
will ask about: why not just always use one model, a coin flip, or a hand-written rule?

  always-small / always-medium / always-large   one tier for everything
  random                                        uniform random tier (mean of 20 seeds)
  rule                                          hand-written keyword/length rule (no learning)
  supervised                                    FULL-information router: one classifier per tier
                                                trained on the train split with ALL tiers' outcomes
                                                (more information than a bandit ever gets)
  oracle                                        best tier per query in hindsight (upper bound,
                                                uses the test answers; not a real router)

Results go to results/baselines_lam<lam>.json and are printed as one table per split.

Usage:
  python baselines.py              # lambda = 0.5
  python baselines.py --lam 1.0
  python baselines.py --sweep      # lambdas 0, 0.1, 0.5, 1, 2, 5 (short summary)
"""
import argparse
import json
import os
import re

import numpy as np
from sklearn.linear_model import LogisticRegression

from simulator import TIERS, Table, evaluate, oracle_arms

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LAMBDAS = [0, 0.1, 0.5, 1, 2, 5]
SMALL, MEDIUM, LARGE = (TIERS.index(t) for t in ("small", "medium", "large"))


def always(arm):
    return lambda rows, X: np.full(len(rows), arm)


def random_policy(seed):
    return lambda rows, X: np.random.default_rng(seed).integers(0, len(TIERS), len(rows))


def rule_tier(text):
    """A rule a developer might write without any data. Decided up front, not tuned on results.
    Returns a tier index for one question text (route.py uses it for new questions too)."""
    words = len(text.split())
    if re.search(r"\bassert\b|\bdef\b|\bpython\b|\bfunction\b", text, re.I):
        return MEDIUM                      # code -> a reasoning model
    if len(re.findall(r"\d+(?:\.\d+)?", text)) >= 3:
        return MEDIUM                      # several numbers -> probably a maths word problem
    if words > 120:
        return LARGE                       # very long (e.g. legal scenarios) -> the biggest model
    return SMALL                           # everything else -> the cheap model


def make_rule(table):
    return lambda rows, X: np.array([rule_tier(table.text[r]) for r in rows])


def make_supervised(table, lam):
    """Full-information baseline: for each tier, learn P(correct | x) from the train split,
    then pick the tier with the highest predicted reward p - lam * avg cost_norm(tier)."""
    tr = table.rows("train")
    models = [LogisticRegression(max_iter=3000, C=1.0).fit(table.X[tr], table.quality[tr, k])
              for k in range(len(TIERS))]
    avg_cost = (table.cost[tr] / table.cost_scale).mean(axis=0)

    def choose(rows, X):
        p = np.column_stack([m.predict_proba(X)[:, 1] for m in models])
        return (p - lam * avg_cost).argmax(axis=1)
    return choose


def run_all(table, lam, splits=("train", "id_test", "ood")):
    out = {}
    for split in splits:
        res = {
            "always-small": evaluate(table, always(SMALL), split, lam),
            "always-medium": evaluate(table, always(MEDIUM), split, lam),
            "always-large": evaluate(table, always(LARGE), split, lam),
        }
        rand = [evaluate(table, random_policy(s), split, lam) for s in range(20)]
        res["random"] = {k: (float(np.mean([r[k] for r in rand])) if k != "mix" else rand[0]["mix"])
                         for k in rand[0]}
        res["random"]["reward_std"] = float(np.std([r["reward"] for r in rand]))
        res["rule"] = evaluate(table, make_rule(table), split, lam)
        res["supervised"] = evaluate(table, make_supervised(table, lam), split, lam)
        res["oracle"] = evaluate(table, lambda rows, X: oracle_arms(table, rows, lam), split, lam)
        out[split] = res
    return out


def print_table(results, lam):
    for split, res in results.items():
        print(f"\n=== {split} (n={res['always-small']['n']}, lambda={lam}) ===")
        print(f"{'policy':14s} {'acc':>5s} {'cost/q $':>10s} {'vs large':>9s} {'reward':>7s} {'regret':>7s}"
              f"   tier mix (small/medium/large)")
        for name, r in res.items():
            mix = "/".join(f"{100 * r['mix'][t]:.0f}" for t in TIERS)
            print(f"{name:14s} {r['accuracy']:5.3f} {r['cost']:10.6f} {r['cost_vs_large']:8.0%} "
                  f"{r['reward']:7.3f} {r['regret']:7.3f}   {mix}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    table = Table()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.sweep:
        print("lambda sweep (id_test): accuracy / cost vs always-large for each policy")
        names = ["always-small", "always-medium", "always-large", "rule", "supervised", "oracle"]
        print(f"{'lambda':>6s} " + " ".join(f"{n:>18s}" for n in names))
        for lam in LAMBDAS:
            res = run_all(table, lam, splits=("id_test",))["id_test"]
            json.dump(res, open(os.path.join(RESULTS_DIR, f"baselines_id_test_lam{lam}.json"), "w"), indent=1)
            print(f"{lam:6.1f} " + " ".join(f"{res[n]['accuracy']:8.3f} / {res[n]['cost_vs_large']:5.0%}  "
                                         for n in names))
        return

    results = run_all(table, args.lam)
    path = os.path.join(RESULTS_DIR, f"baselines_lam{args.lam}.json")
    json.dump(results, open(path, "w"), indent=1)
    print_table(results, args.lam)
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
