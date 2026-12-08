"""Step 6/7: the LinUCB router -- train it with bandit feedback, then test it.

The agent (class LinUCB)
  * keeps, for every tier k, a matrix A_k (d x d, starts as reg * identity) and a vector
    b_k (d, starts at zero); its weights are theta_k = A_k^-1 b_k
  * score_k(x) = theta_k . x  +  alpha * sqrt(x^T A_k^-1 x)
                 (estimate)      (exploration bonus: big when tier k is untried on x-like queries)
  * picks the tier with the highest score, gets ONE reward r, and updates only that tier:
        A_k += x x^T        b_k += r x
  * after training it is frozen and used greedily (alpha = 0): pick argmax theta_k . x

Settings chosen on the TRAIN split only (train on 80% of it, validate on the other 20%):
  features  which input the agent sees: "dense" (14 numbers) or topic groups "k4".."k8"
            (one-hot k-means cluster, optionally + the 5 hand signals)
  alpha     exploration strength          reg     how strongly weights are pulled to 0
  epochs    passes over the training stream (each pass is still bandit feedback:
            one tier tried per query per pass, rewards of the others never shown)

Then for every lambda in 0, 0.1, 0.5, 1, 2, 5 and 20 random training orders (seeds):
train on the 554 train queries, freeze, evaluate on id_test and ood.

  python linucb.py              # full experiment (a few minutes: most of it is tuning)
  python linucb.py --quick      # lambda 0.5 only, 3 seeds, small tuning grid
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

from baselines import LAMBDAS, RESULTS_DIR, run_all
from simulator import TIERS, Table, evaluate

GRID = dict(features=["dense", "k4", "k6", "k8", "k6+hand", "k8+hand"],
            alpha=[0.5, 1.0, 2.0, 3.0], reg=[1.0, 5.0], epochs=[1, 3])
QUICK_GRID = dict(features=["dense", "k6"], alpha=[1.0, 2.0], reg=[1.0], epochs=[1, 3])
N_SEEDS = 20
TUNE_SEEDS = 5


class LinUCB:
    """Disjoint LinUCB (Li et al., 2010): one ridge-regression model per arm."""

    def __init__(self, d, n_arms, alpha=1.0, reg=1.0, seed=0):
        self.alpha = alpha
        self.A_inv = np.stack([np.eye(d) / reg for _ in range(n_arms)])  # inverse of A_k = reg * I
        self.b = np.zeros((n_arms, d))
        self.rng = np.random.default_rng(seed)

    def theta(self):
        return np.einsum("kij,kj->ki", self.A_inv, self.b)               # theta_k = A_k^-1 b_k

    def scores(self, x, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        est = self.theta() @ x
        bonus = np.sqrt(np.einsum("i,kij,j->k", x, self.A_inv, x))
        return est + alpha * bonus

    def select(self, x):
        s = self.scores(x)
        best = np.flatnonzero(np.isclose(s, s.max()))
        return int(self.rng.choice(best))                                # random tie-break

    def update(self, arm, x, r):
        Ainv = self.A_inv[arm]
        Ax = Ainv @ x
        self.A_inv[arm] = Ainv - np.outer(Ax, Ax) / (1.0 + x @ Ax)       # Sherman-Morrison
        self.b[arm] += r * x

    def greedy(self):
        """Frozen policy for testing: pick the best ESTIMATE, no exploration."""
        th = self.theta()
        return lambda rows, X: (X @ th.T).argmax(axis=1)


def train(table, rows, lam, cfg, seed, mu=0.0):
    """Online training on `rows` with bandit feedback. Returns the agent and the regret at
    every step (regret uses the full table only as a MEASUREMENT for the learning curve)."""
    X = table.feature_sets[cfg["features"]]
    agent = LinUCB(X.shape[1], len(TIERS), alpha=cfg["alpha"], reg=cfg["reg"], seed=seed)
    rng = np.random.default_rng(seed)
    regret = []
    for _ in range(cfg["epochs"]):
        order = rng.permutation(rows)
        R = table.rewards(order, lam, mu)             # hidden from the agent (mu: Step 12 speed)
        for step, row in enumerate(order):
            arm = agent.select(X[row])
            r = R[step, arm]                          # the ONLY number the agent is told
            agent.update(arm, X[row], r)
            regret.append(R[step].max() - r)
    return agent, np.array(regret)


def tune(table, lam, grid):
    """Pick the settings on the TRAIN split only: 80% to train, 20% to validate."""
    tr = table.rows("train")
    best, scores = None, []
    for f, a, reg, ep in itertools.product(grid["features"], grid["alpha"], grid["reg"], grid["epochs"]):
        cfg = dict(features=f, alpha=a, reg=reg, epochs=ep)
        vals = []
        for s in range(TUNE_SEEDS):
            perm = np.random.default_rng(1000 + s).permutation(tr)
            cut = int(0.8 * len(perm))
            agent, _ = train(table, perm[:cut], lam, cfg, seed=s)
            val = perm[cut:]
            arms = agent.greedy()(val, table.feature_sets[f][val])
            vals.append(table.rewards(val, lam)[np.arange(len(val)), arms].mean())
        scores.append((float(np.mean(vals)), cfg))
    scores.sort(key=lambda z: -z[0])
    best = scores[0][1]
    # validation score of the best single tier, for reference
    single = max(np.mean([table.rewards(np.random.default_rng(1000 + s).permutation(tr)[int(0.8 * len(tr)):],
                                        lam)[:, k].mean() for s in range(TUNE_SEEDS)]) for k in range(len(TIERS)))
    return best, scores[:5], float(single)


def summarize(runs):
    keys = ["accuracy", "cost", "cost_vs_large", "reward", "regret"]
    out = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in keys}
    out["mix"] = {t: float(np.mean([r["mix"][t] for r in runs])) for t in TIERS}
    return out


def run_experiment(table, lambdas, n_seeds, grid):
    results = {}
    for lam in lambdas:
        cfg, top5, single = tune(table, lam, grid)
        X = table.feature_sets[cfg["features"]]
        evals = {"id_test": [], "ood": []}
        curves = []
        for s in range(n_seeds):
            agent, regret = train(table, table.rows("train"), lam, cfg, seed=s)
            curves.append(regret)
            for split in evals:
                evals[split].append(evaluate(table, agent.greedy(), split, lam, X=X))
        x = X[table.rows("id_test")[0]]
        t0 = time.perf_counter()
        for _ in range(1000):
            agent.scores(x, alpha=0.0).argmax()
        decision_ms = time.perf_counter() - t0            # seconds for 1000 = ms per decision
        results[lam] = dict(config=cfg, validation_top5=top5, validation_best_single_tier=single,
                            id_test=summarize(evals["id_test"]), ood=summarize(evals["ood"]),
                            curve_mean=np.mean(curves, axis=0).tolist(),
                            curve_std=np.std(curves, axis=0).tolist(),
                            decision_ms=decision_ms, final_theta=agent.theta().tolist())
        r = results[lam]
        print(f"lambda={lam:<4} chosen {cfg}  (validation {top5[0][0]:.3f} vs best single tier {single:.3f})")
        print(f"            id_test reward {r['id_test']['reward'][0]:.3f}+/-{r['id_test']['reward'][1]:.3f}   "
              f"ood reward {r['ood']['reward'][0]:.3f}+/-{r['ood']['reward'][1]:.3f}   {decision_ms:.3f} ms/decision")
    return results


def print_comparison(results, baselines, lam):
    for split in ("id_test", "ood"):
        print(f"\n=== {split}, lambda={lam} ===")
        print(f"{'policy':14s} {'acc':>13s} {'cost vs large':>15s} {'reward':>15s} {'regret':>7s}   mix s/m/l")
        for name, r in baselines[split].items():
            mix = "/".join(f"{100 * r['mix'][t]:.0f}" for t in TIERS)
            print(f"{name:14s} {r['accuracy']:13.3f} {r['cost_vs_large']:15.0%} {r['reward']:15.3f} "
                  f"{r['regret']:7.3f}   {mix}")
        r = results[lam][split]
        mix = "/".join(f"{100 * r['mix'][t]:.0f}" for t in TIERS)
        print(f"{'LinUCB':14s} {r['accuracy'][0]:7.3f}+/-{r['accuracy'][1]:.3f} "
              f"{r['cost_vs_large'][0]:9.0%}+/-{100 * r['cost_vs_large'][1]:.0f}% "
              f"{r['reward'][0]:9.3f}+/-{r['reward'][1]:.3f} {r['regret'][0]:7.3f}   {mix}")


def plot(results, table, baselines_by_lam):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) learning curve: moving-average regret per training step (all passes), mean over seeds
    lam = 0.5 if 0.5 in results else list(results)[0]
    m = np.array(results[lam]["curve_mean"])
    steps = np.arange(1, len(m) + 1)
    win = 50
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps[win - 1:], np.convolve(m, np.ones(win) / win, mode="valid"),
            label=f"LinUCB ({win}-step moving average, mean of {N_SEEDS} seeds)")
    tr = table.rows("train")
    R = table.rewards(tr, lam)
    for name, arm in (("always-small", 0), ("always-medium", 1), ("always-large", 2)):
        reg = (R.max(axis=1) - R[:, arm]).mean()
        ax.axhline(reg, ls="--", lw=1, color="gray")
        ax.text(len(m), reg, f" {name}", va="center", fontsize=8, color="gray")
    n_train = len(tr)
    for e in range(1, results[lam]["config"]["epochs"]):
        ax.axvline(e * n_train, color="lightgray", lw=0.8)
    ax.set_xlabel(f"training steps ({results[lam]['config']['epochs']} pass(es) over {n_train} queries)")
    ax.set_ylabel("regret per query (lower is better)")
    ax.set_title(f"Learning curve on the train stream (lambda={lam})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "learning_curve.png"), dpi=150)
    plt.close(fig)

    # 2) cost-quality curve: accuracy vs cost (relative to always-large) as lambda varies
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    lams = sorted(results)
    for ax, split in zip(axes, ("id_test", "ood")):
        xs = [100 * results[l][split]["cost_vs_large"][0] for l in lams]
        ys = [results[l][split]["accuracy"][0] for l in lams]
        es = [results[l][split]["accuracy"][1] for l in lams]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label="LinUCB (lambda sweep)")
        for l, x_, y_ in zip(lams, xs, ys):
            ax.annotate(f"λ={l}", (x_, y_), textcoords="offset points", xytext=(4, -10), fontsize=7)
        sup_x = [100 * baselines_by_lam[l][split]["supervised"]["cost_vs_large"] for l in lams]
        sup_y = [baselines_by_lam[l][split]["supervised"]["accuracy"] for l in lams]
        ax.plot(sup_x, sup_y, marker="s", ls=":", label="supervised (lambda sweep)")
        b = baselines_by_lam[lams[0]][split]
        for name, mk in (("always-small", "v"), ("always-medium", "D"), ("always-large", "^"),
                         ("rule", "P"), ("random", "x")):
            ax.scatter(100 * b[name]["cost_vs_large"], b[name]["accuracy"], marker=mk, s=50, label=name)
        orc = baselines_by_lam[0.5 if 0.5 in baselines_by_lam else lams[0]][split]["oracle"]
        ax.scatter(100 * orc["cost_vs_large"], orc["accuracy"], marker="*", s=120, label="oracle (λ=0.5)")
        ax.set_title(split)
        ax.set_xlabel("cost, % of always-large")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Cost-quality trade-off (up and to the left is better)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "cost_quality.png"), dpi=150)
    plt.close(fig)


def main():
    global N_SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="lambda 0.5 only, 3 seeds, small grid")
    args = ap.parse_args()
    lambdas = [0.5] if args.quick else LAMBDAS
    grid = QUICK_GRID if args.quick else GRID
    if args.quick:
        N_SEEDS = 3
    table = Table()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    n_cfg = int(np.prod([len(v) for v in grid.values()]))
    print(f"LinUCB: {len(table.rows('train'))} train queries, tuning {n_cfg} settings x {TUNE_SEEDS} seeds "
          f"per lambda, then {N_SEEDS} seeds, lambdas {lambdas}\n")
    t0 = time.time()
    results = run_experiment(table, lambdas, N_SEEDS, grid)
    baselines_by_lam = {lam: run_all(table, lam, splits=("id_test", "ood")) for lam in lambdas}
    ref = 0.5 if 0.5 in lambdas else lambdas[0]
    print_comparison(results, baselines_by_lam[ref], ref)

    print("\nlambda sweep, reward (higher is better):")
    print(f"  {'split':8s} {'lambda':>6s} {'LinUCB':>14s} {'best single':>12s} {'rule':>7s} {'supervised':>11s} {'oracle':>7s}")
    for split in ("id_test", "ood"):
        for lam in lambdas:
            r, b = results[lam][split], baselines_by_lam[lam][split]
            single = max(b[n]["reward"] for n in ("always-small", "always-medium", "always-large"))
            print(f"  {split:8s} {lam:6.1f} {r['reward'][0]:8.3f}+/-{r['reward'][1]:.3f} {single:12.3f} "
                  f"{b['rule']['reward']:7.3f} {b['supervised']['reward']:11.3f} {b['oracle']['reward']:7.3f}")

    json.dump({str(k): v for k, v in results.items()},
              open(os.path.join(RESULTS_DIR, "linucb_results.json"), "w"))
    plot(results, table, baselines_by_lam)
    print(f"\nsaved results/linucb_results.json, results/learning_curve.png, results/cost_quality.png "
          f"({time.time() - t0:.0f} s total)")


if __name__ == "__main__":
    main()
