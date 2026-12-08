#!/usr/bin/env python3
"""
cascade2.py  --  Step B, part 2: the learned entry-tier router.

THE QUESTION
------------
Part 1 showed that the right ENTRY tier changes by task: medium for code,
maths and science; small plus repair for knowledge and open QA. Picking
correctly per source was worth about +0.10 reward on OOD over the best
single fixed policy.

Can a router learn that by itself, from bandit feedback, without being told?

THE THREE POLICIES
------------------
  router-alone      your LinUCB, trained on the usual reward, no cascade.
                    (the thing to beat)

  router+cascade    the SAME trained router, with the cascade bolted on at
                    test time. The router never knew escalation existed when
                    it was learning. This is what retry.py does today.

  cascade-aware     the same LinUCB and the same features, but trained on a
                    DIFFERENT reward: the reward of the whole chain that
                    follows the entry choice -- including the second call it
                    will have to pay for.

Only the third one can learn "do not start cheap where mistakes are
invisible", because only its reward reflects that.

HOW TRAINING WORKS (unchanged from linucb.py)
---------------------------------------------
Shuffle the train rows, show one question at a time, the agent picks one
arm, and it is told the reward of ONLY that arm. Bandit feedback. The
cascade-aware version differs in one line: which reward table it reads.

Hyperparameters come from results/linucb_results.json -- the config your own
tuning already chose per lambda. Nothing is re-tuned here, so the three
policies are compared on identical settings.

FILES
-----
Reads : everything cascade.py reads, plus results/linucb_results.json
        and your simulator.py / linucb.py / features.py
Writes: results/cascade_part2.json, results/cascade_part2.png
Run   : python cascade2.py
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

import simulator
import linucb as linucb_mod
from cascade import load_everything, run_cascade, TIERS

RESULTS_IN  = os.path.join("results", "linucb_results.json")
OUT_JSON    = os.path.join("results", "cascade_part2.json")
OUT_PNG     = os.path.join("results", "cascade_part2.png")

DEFAULT_LAMBDAS = [0.0, 0.1, 0.5, 1.0, 2.0]
N_SEEDS = 20


# ------------------------------------------------- cascade outcome tables

def cascade_tables(table, records, repairs, use_repair, escalate_to="large"):
    """
    For every question and every possible ENTRY tier, play the cascade and
    record what it finally got and what it cost.

    Returns three (n_queries x 3) arrays: quality, cost, seconds -- lined up
    with table.ids, so they can be used exactly like table.quality/table.cost.
    """
    n = len(table.ids)
    q = np.zeros((n, 3))
    c = np.zeros((n, 3))
    s = np.zeros((n, 3))
    esc = np.zeros((n, 3))
    for i, qid in enumerate(table.ids):
        rec = records[qid]
        for a, tier in enumerate(TIERS):
            qq, cc, ss, _path, escalated, _rep = run_cascade(
                rec, repairs, tier, use_repair, escalate_to)
            q[i, a], c[i, a], s[i, a], esc[i, a] = qq, cc, ss, float(escalated)
    return q, c, s, esc


def reward_from(q, c, lam, cost_scale):
    """Same reward definition as simulator.py, with mu = 0."""
    return q - lam * (c / cost_scale)


# ------------------------------------------------- training and evaluation

def train_router(X, rows, R, cfg, seed):
    """
    One training run. Identical in shape to linucb.train: walk the shuffled
    train stream, pick an arm, receive only that arm's reward, update.

    X    : feature matrix (n_queries x d)
    rows : indices of the train split
    R    : reward table (n_queries x 3) -- THIS is what differs between the
           plain router and the cascade-aware one
    """
    rng = np.random.default_rng(seed)
    model = linucb_mod.LinUCB(d=X.shape[1], n_arms=3,
                              alpha=float(cfg.get("alpha", 1.0)),
                              reg=float(cfg.get("reg", 1.0)),
                              seed=seed)
    order = np.array(rows)
    for _ in range(int(cfg.get("epochs", 1))):
        rng.shuffle(order)
        for i in order:
            x = X[i]
            arm = int(model.select(x))
            model.update(arm, x, float(R[i, arm]))
    return model


def choose_greedy(model, X, rows):
    """Learning off: take the best-looking arm, no exploration bonus."""
    return np.array([int(np.argmax(model.scores(X[i], alpha=0.0)))
                     for i in rows])


def score_choices(arms, rows, q, c, esc, lam, cost_scale, large_cost):
    n = len(rows)
    qq = np.array([q[i, a] for i, a in zip(rows, arms)])
    cc = np.array([c[i, a] for i, a in zip(rows, arms)])
    ee = np.array([esc[i, a] for i, a in zip(rows, arms)])
    mix = {TIERS[a]: float(np.mean(arms == a)) for a in range(3)}
    return {
        "accuracy": float(qq.mean()),
        "cost_per_query": float(cc.mean()),
        "cost_vs_always_large": float(cc.mean() / large_cost),
        "reward": float(qq.mean() - lam * (cc.mean() / cost_scale)),
        "escalation_rate": float(ee.mean()),
        "entry_mix": mix,
    }


def mean_std(dicts, key):
    vals = [d[key] for d in dicts]
    return float(np.mean(vals)), float(np.std(vals))


# ------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambdas", default=None)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--escalate-to", default="large", choices=["large", "next"])
    ap.add_argument("--no-repair", action="store_true",
                    help="cascade without the repair step")
    args = ap.parse_args()

    lambdas = ([float(x) for x in args.lambdas.split(",")]
               if args.lambdas else DEFAULT_LAMBDAS)
    use_repair = not args.no_repair

    print("\nLoading...")
    table = simulator.Table()
    records, repairs = load_everything()
    cost_scale = float(table.cost_scale)
    print(f"  table: {len(table.ids)} queries, cost_scale=${cost_scale:.6f}")

    missing = [q for q in table.ids if q not in records]
    if missing:
        raise SystemExit(f"{len(missing)} table ids missing from the log "
                         f"records, e.g. {missing[:3]}")

    # The tuned settings your own linucb.py chose, per lambda.
    tuned = {}
    if os.path.exists(RESULTS_IN):
        raw = json.load(open(RESULTS_IN, encoding="utf-8"))
        for k, v in raw.items():
            if isinstance(v, dict) and "config" in v:
                tuned[float(k)] = v["config"]
        print(f"  tuned configs found for lambdas: {sorted(tuned)}")
    else:
        print("  note: results/linucb_results.json not found -- "
              "using alpha=1, reg=1, dense features, 1 epoch")

    # Cascade outcome tables (entry tier -> final outcome).
    cq, cc_, cs, cesc = cascade_tables(table, records, repairs,
                                       use_repair, args.escalate_to)
    # No-cascade outcome tables come straight from the simulator.
    nq, nc = table.quality, table.cost
    nesc = np.zeros_like(cq)

    rows_by_split = {s: np.array(table.rows(s)) for s in ("train", "id_test", "ood")}
    train_rows = rows_by_split["train"]

    results = {}
    for lam in lambdas:
        cfg = tuned.get(lam, {"features": "dense", "alpha": 1.0,
                              "reg": 1.0, "epochs": 1})
        feat_name = cfg.get("features", "dense")
        X = table.feature_sets.get(feat_name)
        if X is None:
            print(f"  warning: feature set '{feat_name}' not found; using dense")
            X = table.feature_sets["dense"]

        R_plain = reward_from(nq, nc, lam, cost_scale)
        R_casc  = reward_from(cq, cc_, lam, cost_scale)

        print(f"\n{'=' * 82}")
        print(f"lambda={lam}   features={feat_name}  alpha={cfg.get('alpha')}  "
              f"reg={cfg.get('reg')}  epochs={cfg.get('epochs')}  "
              f"seeds={args.seeds}")

        runs = defaultdict(lambda: defaultdict(list))
        for seed in range(args.seeds):
            m_plain = train_router(X, train_rows, R_plain, cfg, seed)
            m_casc  = train_router(X, train_rows, R_casc,  cfg, seed)

            for split in ("id_test", "ood"):
                rows = rows_by_split[split]
                large_cost = float(nc[rows, 2].mean())

                a_plain = choose_greedy(m_plain, X, rows)
                a_casc  = choose_greedy(m_casc,  X, rows)

                runs[split]["router-alone"].append(
                    score_choices(a_plain, rows, nq, nc, nesc,
                                  lam, cost_scale, large_cost))
                runs[split]["router+cascade"].append(
                    score_choices(a_plain, rows, cq, cc_, cesc,
                                  lam, cost_scale, large_cost))
                runs[split]["cascade-aware"].append(
                    score_choices(a_casc, rows, cq, cc_, cesc,
                                  lam, cost_scale, large_cost))

        for split in ("id_test", "ood"):
            print(f"\n  {split}  (n={len(rows_by_split[split])})")
            print(f"  {'policy':<18}{'reward':>16}{'acc':>8}{'cost%':>8}"
                  f"{'esc%':>7}   entry mix s/m/l")
            for name in ("router-alone", "router+cascade", "cascade-aware"):
                ds = runs[split][name]
                rm, rs = mean_std(ds, "reward")
                am, _  = mean_std(ds, "accuracy")
                cm, _  = mean_std(ds, "cost_vs_always_large")
                em, _  = mean_std(ds, "escalation_rate")
                mix = {t: np.mean([d["entry_mix"][t] for d in ds]) for t in TIERS}
                print(f"  {name:<18}{rm:>9.3f}+-{rs:<5.3f}{am:>8.3f}"
                      f"{100*cm:>7.0f}%{100*em:>6.0f}%"
                      f"   {mix['small']:.2f}/{mix['medium']:.2f}/{mix['large']:.2f}")
                results[f"{split}|{lam}|{name}"] = {
                    "reward_mean": rm, "reward_std": rs,
                    "accuracy": am, "cost_vs_always_large": cm,
                    "escalation_rate": em,
                    "entry_mix": {k: float(v) for k, v in mix.items()},
                    "config": cfg,
                }

            # How often did cascade-aware beat router-alone, seed for seed?
            a = [d["reward"] for d in runs[split]["cascade-aware"]]
            b = [d["reward"] for d in runs[split]["router-alone"]]
            wins = sum(1 for x, y in zip(a, b) if x > y)
            print(f"  cascade-aware beats router-alone in "
                  f"{wins}/{len(a)} seeds")
            results[f"{split}|{lam}|wins_vs_router_alone"] = wins

    os.makedirs("results", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"lambdas": lambdas, "seeds": args.seeds,
                   "use_repair": use_repair, "escalate_to": args.escalate_to,
                   "results": results}, f, indent=2)
    print(f"\nSaved {OUT_JSON}")

    try:
        plot(results, lambdas)
        print(f"Saved {OUT_PNG}")
    except Exception as e:
        print(f"(plot skipped: {e})")


def plot(results, lambdas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ("id_test", "ood")):
        for name, style in (("router-alone", "o-"),
                            ("router+cascade", "s--"),
                            ("cascade-aware", "^-")):
            xs, ys, es = [], [], []
            for lam in lambdas:
                k = f"{split}|{lam}|{name}"
                if k in results:
                    xs.append(lam)
                    ys.append(results[k]["reward_mean"])
                    es.append(results[k]["reward_std"])
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt=style, capsize=3, label=name)
        ax.set_title(split)
        ax.set_xlabel("lambda (how much cost matters)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("reward")
    axes[0].legend()
    fig.suptitle("Does knowing about the cascade change where the router starts?")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)


if __name__ == "__main__":
    main()