"""Step 13: "retry on large" -- the simplest fair cascade.

Problem: the medium model (gpt-oss-20b) sometimes thinks until it hits the 2,048-token cap and
returns an EMPTY answer (5% of all questions; 21% on NQ, 14% on TriviaQA, 7% on MBPP). That
answer is wrong AND expensive (it paid for 2,048 thinking tokens).

Fix: after the routed model answers, check ONE thing that is visible at run time without
knowing the correct answer: did it stop because it ran out of tokens (finish_reason == "length")?
If yes (and it was not already large), ask large and use large's answer.
  cost    = failed attempt + large call     (we pay for both)
  time    = failed attempt + large call
  correct = large's result
The router itself is unchanged (same training, same settings as linucb.py, 20 seeds).

Outputs results/retry_results.json and results/retry_run.log
  python retry.py
"""
import json
import os

import numpy as np

import config
from baselines import LARGE, RESULTS_DIR, make_rule
from linucb import train
from simulator import TIERS, Table

LAMS = [0.1, 0.5, 1]
N_SEEDS = 20
SPLITS = ("id_test", "ood")


def ran_out_table(t):
    fin = {}
    for line in open(config.LOG_PATH, encoding="utf-8"):
        r = json.loads(line)
        if r["tier"] in TIERS:
            fin[(r["id"], r["tier"])] = r["finish_reason"]
    return np.array([[fin[(i, k)] == "length" for k in TIERS] for i in t.ids])


def score(t, out, arms, rows, lam, retry):
    q = t.quality[rows, arms].astype(float)
    c = t.cost[rows, arms].copy()
    s = t.latency[rows, arms].copy()
    bad = out[rows, arms] & (arms != LARGE) if retry else np.zeros(len(rows), bool)
    q[bad] = t.quality[rows[bad], LARGE]
    c[bad] += t.cost[rows[bad], LARGE]
    s[bad] += t.latency[rows[bad], LARGE]
    return dict(reward=float((q - lam * c / t.cost_scale).mean()), accuracy=float(q.mean()),
                cost_vs_large=float(c.sum() / t.cost[rows, LARGE].sum()), seconds=float(s.mean()),
                retried=float(bad.mean()))


def mean_sd(runs):
    return {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in runs[0]}


def main():
    t = Table()
    out = ran_out_table(t)
    print("ran out of tokens (whole log), small/medium/large:", out.sum(0).tolist(), "of", len(t.ids))
    lin = json.load(open(os.path.join(RESULTS_DIR, "linucb_results.json")))
    results = {}
    for lam in LAMS:
        cfg = lin[str(lam)]["config"]
        X = t.feature_sets[cfg["features"]]
        arms_by_seed = {s: train(t, t.rows("train"), lam, cfg, s)[0].greedy() for s in range(N_SEEDS)}
        results[str(lam)] = {}
        for split in SPLITS:
            rows = t.rows(split)
            picks = [arms_by_seed[s](rows, X[rows]) for s in range(N_SEEDS)]
            rule = np.asarray(make_rule(t)(rows, None))
            large = np.full(len(rows), LARGE)
            res = {"router": mean_sd([score(t, out, a, rows, lam, False) for a in picks]),
                   "router+retry": mean_sd([score(t, out, a, rows, lam, True) for a in picks]),
                   "rule": score(t, out, rule, rows, lam, False),
                   "rule+retry": score(t, out, rule, rows, lam, True),
                   "always-large": score(t, out, large, rows, lam, False)}
            results[str(lam)][split] = res
            print(f"\n=== lambda={lam} {split} ===")
            for name, r in res.items():
                g = (lambda k: r[k][0]) if isinstance(r["reward"], list) else (lambda k: r[k])
                sd = f"±{r['reward'][1]:.3f}" if isinstance(r["reward"], list) else ""
                print(f"  {name:13s} score {g('reward'):6.3f}{sd:7s} correct {g('accuracy'):6.1%} "
                      f"cost {g('cost_vs_large'):4.0%} time {g('seconds'):.2f}s retried {g('retried'):.1%}")
    json.dump(results, open(os.path.join(RESULTS_DIR, "retry_results.json"), "w"), indent=1)
    print("\nsaved results/retry_results.json")


if __name__ == "__main__":
    main()
