"""Step 12: make the router care about SPEED as well as cost.

    reward = correct - lam * cost_norm - mu * latency_norm

latency_norm = the logged answer time of that model on that question, divided by the
average large-model time (~0.99 s; capped at 5 s, see simulator.py). mu = 0 is the old
router. Bigger mu = waiting matters more.

What the logged times say (median seconds): small 0.2, medium 0.7, large 0.9.
So medium is nearly as SLOW as large while costing ~1/3 less: a speed penalty mostly
pushes the router from medium towards small (or, when small would be wrong, towards large).

For every lam in 0.1 / 0.5 / 1 and mu in 0 / 0.1 / 0.25 / 0.5 / 1:
  * baselines (always-small/medium/large, rule, oracle) scored with the same reward
  * the main LinUCB router, same settings as linucb.py chose for that lam (NOT re-tuned
    per mu, so mu = 0 reproduces Step 8 exactly), trained with the speed term, 20 seeds
Reported on ID test and OOD: score, accuracy, cost vs large, mean and p90 answer time.

Outputs: results/latency_results.json, results/latency.png, results/latency_run.log
  python latency.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import LARGE, MEDIUM, RESULTS_DIR, SMALL, always, make_rule
from linucb import train
from simulator import TIERS, Table, evaluate, oracle_arms

LAMS = [0.1, 0.5, 1]
MUS = [0, 0.1, 0.25, 0.5, 1]
N_SEEDS = 20
SPLITS = ("id_test", "ood")
KEYS = ("reward", "accuracy", "cost_vs_large", "seconds", "seconds_p90", "seconds_vs_large")


def baselines(t, lam, mu):
    pols = {"always-small": always(SMALL), "always-medium": always(MEDIUM), "always-large": always(LARGE),
            "rule": make_rule(t)}
    out = {}
    for split in SPLITS:
        res = {n: evaluate(t, p, split, lam, mu=mu) for n, p in pols.items()}
        res["oracle"] = evaluate(t, lambda rows, X: oracle_arms(t, rows, lam, mu), split, lam, mu=mu)
        out[split] = res
    return out


def router(t, lam, mu, cfg):
    X = t.feature_sets[cfg["features"]]
    runs = {s: [] for s in SPLITS}
    for seed in range(N_SEEDS):
        agent, _ = train(t, t.rows("train"), lam, cfg, seed, mu=mu)
        for s in SPLITS:
            runs[s].append(evaluate(t, agent.greedy(), s, lam, X=X, mu=mu))
    out = {}
    for s, rs in runs.items():
        out[s] = {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))] for k in KEYS}
        out[s]["mix"] = {tier: float(np.mean([r["mix"][tier] for r in rs])) for tier in TIERS}
        out[s]["per_seed_reward"] = [r["reward"] for r in rs]
    return out


def main():
    t = Table()
    lin = json.load(open(os.path.join(RESULTS_DIR, "linucb_results.json")))
    print(f"latency unit = {t.latency_scale:.3f} s (avg large time on reference train rows, capped at 5 s)")
    results = {}
    for lam in LAMS:
        cfg = lin[str(lam)]["config"]
        for mu in MUS:
            b = baselines(t, lam, mu)
            r = router(t, lam, mu, cfg)
            results[f"{lam}|{mu}"] = dict(lam=lam, mu=mu, config=cfg, router=r, baselines=b)
            print(f"\n=== lambda={lam}  mu={mu}  ({cfg}) ===")
            print(f"  {'split':8s} {'policy':14s} {'score':>13s} {'correct':>8s} {'cost':>6s} "
                  f"{'avg s':>6s} {'p90 s':>6s} {'time':>6s}   mix s/m/l")
            for s in SPLITS:
                rows = [(n, {k: b[s][n][k] for k in KEYS}, b[s][n]["mix"], "") for n in b[s]]
                rr = r[s]
                rows.append(("ROUTER", {k: rr[k][0] for k in KEYS}, rr["mix"], f"±{rr['reward'][1]:.3f}"))
                for n, v, mix, sd in rows:
                    m = "/".join(f"{100 * mix[x]:.0f}" for x in TIERS)
                    print(f"  {s:8s} {n:14s} {v['reward']:7.3f}{sd:>6s} {v['accuracy']:8.1%} "
                          f"{v['cost_vs_large']:6.0%} {v['seconds']:6.2f} {v['seconds_p90']:6.2f} "
                          f"{v['seconds_vs_large']:6.0%}   {m}")
                wins = sum(x > b[s]["rule"]["reward"] for x in rr["per_seed_reward"])
                print(f"  {s:8s} router beats the rule in {wins}/{N_SEEDS} seeds")
    json.dump(results, open(os.path.join(RESULTS_DIR, "latency_results.json"), "w"), indent=1)
    plot(results)


def plot(results):
    lam = 0.5          # baseline points (their accuracy and time do not depend on lam or mu)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, s in zip(axes, SPLITS):
        for l, col in ((0.1, "tab:orange"), (0.5, "tab:blue")):
            xs = [results[f"{l}|{mu}"]["router"][s]["seconds"][0] for mu in MUS]
            ys = [100 * results[f"{l}|{mu}"]["router"][s]["accuracy"][0] for mu in MUS]
            ax.plot(xs, ys, "o-", color=col, label=f"router, λ={l}, as speed weight μ rises")
            for mu, x, y in zip(MUS, xs, ys):
                ax.annotate(f"μ={mu}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7, color=col)
        b = results[f"{lam}|0"]["baselines"][s]
        for n, mk in (("always-small", "v"), ("always-medium", "s"), ("always-large", "^"), ("rule", "D")):
            ax.scatter(b[n]["seconds"], 100 * b[n]["accuracy"], marker=mk, color="gray", zorder=3)
            ax.annotate(n, (b[n]["seconds"], 100 * b[n]["accuracy"]), textcoords="offset points",
                        xytext=(6, -10), fontsize=8, color="dimgray")
        ax.set_xlabel("average answer time per question (s, logged on Groq)")
        ax.set_ylabel("correct (%)")
        ax.set_title("ID test" if s == "id_test" else "OOD (unseen datasets)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Speed vs accuracy: adding a latency penalty μ to the reward")
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "latency.png")
    fig.savefig(path, dpi=130)
    print(f"\nsaved results/latency_results.json and {path}")


if __name__ == "__main__":
    main()
