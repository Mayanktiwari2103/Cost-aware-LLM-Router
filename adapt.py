"""Step 8: can the router keep learning "on the job" when the questions change?

The frozen router (trained on arc_easy / mmlu / gsm8k) does badly on the unseen OOD
sources (arc_challenge, mbpp code, triviaqa). Here it keeps learning while it works.

Each OOD query is handled like in deployment:
    1. the router picks a tier       <- THIS choice is what gets scored
    2. it is told that tier's reward (bandit feedback, nothing else)
    3. it updates itself, then the next query arrives
So every score is made BEFORE the router learns from that query (no peeking).

Compared on the same shuffled stream of the 500 OOD queries (20 orders = 20 seeds):
    frozen        trained on train, never updates                     (what linucb.py tested)
    adaptive      trained on train, keeps learning on the OOD stream  (the new idea)
    scratch       no pre-training, learns only on the OOD stream
    always-small / always-medium / always-large / rule / oracle   (fixed references)

It uses the same settings linucb.py chose for each lambda (results/linucb_results.json).

  python adapt.py               # lambda 0.5 in detail + a short lambda sweep
"""
import json
import os

import numpy as np

from baselines import LAMBDAS, RESULTS_DIR, make_rule
from linucb import LinUCB, train
from simulator import TIERS, Table

N_SEEDS = 20
WINDOW = 100          # queries per block in the "over time" table


def online_run(table, agent, X, order, lam, learn):
    """Serve `order` one query at a time; return the reward of each choice (scored before learning)."""
    R = table.rewards(order, lam)
    got, arms = np.empty(len(order)), np.empty(len(order), dtype=int)
    for i, row in enumerate(order):
        a = agent.select(X[row]) if learn else int((agent.theta() @ X[row]).argmax())
        got[i], arms[i] = R[i, a], a
        if learn:
            agent.update(a, X[row], R[i, a])
    return got, arms


def run(table, lam, cfg):
    X = table.feature_sets[cfg["features"]]
    ood = table.rows("ood")
    rule = make_rule(table)
    out = {k: [] for k in ("frozen", "adaptive", "scratch", "always-small", "always-medium",
                           "always-large", "rule", "oracle")}
    acc = {k: [] for k in ("frozen", "adaptive", "scratch")}
    mix = {k: [] for k in ("frozen", "adaptive", "scratch")}
    for s in range(N_SEEDS):
        order = np.random.default_rng(500 + s).permutation(ood)
        R = table.rewards(order, lam)
        Q = table.quality[order]

        pre, _ = train(table, table.rows("train"), lam, cfg, seed=s)       # practice on train
        frozen_theta = pre.theta()
        f_arms = (X[order] @ frozen_theta.T).argmax(axis=1)
        out["frozen"].append(R[np.arange(len(order)), f_arms])
        acc["frozen"].append(Q[np.arange(len(order)), f_arms].mean())
        mix["frozen"].append(np.bincount(f_arms, minlength=3) / len(order))

        adapt_agent, _ = train(table, table.rows("train"), lam, cfg, seed=s)
        got, arms = online_run(table, adapt_agent, X, order, lam, learn=True)
        out["adaptive"].append(got)
        acc["adaptive"].append(Q[np.arange(len(order)), arms].mean())
        mix["adaptive"].append(np.bincount(arms, minlength=3) / len(order))

        fresh = LinUCB(X.shape[1], len(TIERS), alpha=cfg["alpha"], reg=cfg["reg"], seed=s)
        got, arms = online_run(table, fresh, X, order, lam, learn=True)
        out["scratch"].append(got)
        acc["scratch"].append(Q[np.arange(len(order)), arms].mean())
        mix["scratch"].append(np.bincount(arms, minlength=3) / len(order))

        for name, k in (("always-small", 0), ("always-medium", 1), ("always-large", 2)):
            out[name].append(R[:, k])
        out["rule"].append(R[np.arange(len(order)), rule(order, None)])
        out["oracle"].append(R.max(axis=1))
    return ({k: np.array(v) for k, v in out.items()},
            {k: float(np.mean(v)) for k, v in acc.items()},
            {k: np.mean(v, axis=0) for k, v in mix.items()})


def main():
    table = Table()
    saved = json.load(open(os.path.join(RESULTS_DIR, "linucb_results.json")))
    lam = 0.5
    cfg = saved[str(lam)]["config"]
    print(f"OOD stream: {len(table.rows('ood'))} queries, {N_SEEDS} random orders, lambda={lam}, settings {cfg}\n")
    rewards, accs, mixes = run(table, lam, cfg)

    # 1) whole-stream average reward
    print("average reward over the whole OOD stream (higher is better):")
    for name, r in rewards.items():
        per_seed = r.mean(axis=1)
        extra = ""
        if name in accs:
            m = mixes[name]
            extra = f"   accuracy {accs[name]:.3f}   mix s/m/l {100*m[0]:.0f}/{100*m[1]:.0f}/{100*m[2]:.0f}"
        print(f"  {name:14s} {per_seed.mean():.3f} +/- {per_seed.std():.3f}{extra}")

    # 2) over time: does the adaptive router get better as it sees more OOD queries?
    n = rewards["frozen"].shape[1]
    blocks = [(i, min(i + WINDOW, n)) for i in range(0, n, WINDOW)]
    print(f"\naverage reward per block of {WINDOW} OOD queries (does it improve over time?):")
    print("  " + f"{'queries':>14s} " + " ".join(f"{f'{a+1}-{b}':>9s}" for a, b in blocks))
    for name in ("frozen", "adaptive", "scratch", "always-medium", "rule", "oracle"):
        r = rewards[name]
        print(f"  {name:>14s} " + " ".join(f"{r[:, a:b].mean():9.3f}" for a, b in blocks))

    # 3) short lambda sweep (whole-stream averages)
    print("\nlambda sweep, whole-stream reward:")
    print(f"  {'lambda':>6s} {'frozen':>8s} {'adaptive':>9s} {'scratch':>8s} {'best single':>12s} {'rule':>7s} {'oracle':>7s}")
    sweep = {}
    for l in LAMBDAS:
        rw, _, _ = run(table, l, saved[str(l)]["config"])
        best_single = max(rw[k].mean() for k in ("always-small", "always-medium", "always-large"))
        sweep[l] = {k: float(v.mean()) for k, v in rw.items()}
        print(f"  {l:6.1f} {rw['frozen'].mean():8.3f} {rw['adaptive'].mean():9.3f} {rw['scratch'].mean():8.3f} "
              f"{best_single:12.3f} {rw['rule'].mean():7.3f} {rw['oracle'].mean():7.3f}")

    # 4) plot: running average reward along the stream at lambda 0.5
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    steps = np.arange(1, n + 1)
    for name, style in (("adaptive", "-"), ("frozen", "-"), ("scratch", "-"),
                        ("always-medium", "--"), ("rule", "--")):
        ax.plot(steps, (np.cumsum(rewards[name], axis=1) / steps).mean(axis=0), style, label=name)
    ax.set_xlabel("OOD queries handled so far")
    ax.set_ylabel("average reward so far (higher is better)")
    ax.set_title(f"Learning on the job on unseen sources (lambda={lam}, {N_SEEDS} orders)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "adaptation.png"), dpi=150)

    json.dump({"lambda_0.5": {k: float(v.mean()) for k, v in rewards.items()},
               "accuracy_0.5": accs, "sweep": {str(k): v for k, v in sweep.items()}},
              open(os.path.join(RESULTS_DIR, "adaptation_results.json"), "w"), indent=1)
    print("\nsaved results/adaptation.png and results/adaptation_results.json")


if __name__ == "__main__":
    main()
