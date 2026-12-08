"""Step 9: a router that stays good on question types it never trained on (OOD).

Why plain LinUCB (linucb.py) failed on OOD
  * it trained on arc_easy / mmlu / gsm8k only, so it never saw code or trivia;
  * its hand signals blew up on new types (has_code is 8 standard deviations above anything
    in training for MBPP), and the linear model extrapolated that into "pick large";
  * so on OOD it sent 27% of questions to the most expensive tier and lost to the rule.

What this file changes (three standard ideas)
  1. transferable features  "task" / "task+hand" (simulator.py): how much the query looks like
     each of 8 fixed task descriptions (math, code, science, trivia, ...) + clipped hand signals.
  2. a familiarity gate     familiarity = average cosine similarity of the query to its 5 most
     similar TRAINING questions. If it is below tau, the query looks unlike anything the router
     learned from, so the router does not trust its own guess and uses a safe default instead:
     the hand-written rule (the project's existing baseline policy).
     (= "only deviate from the baseline policy where the data supports it": safe policy
     improvement, Laroche et al. 2019, with a nearest-neighbour OOD detector.)
     The fallback is FIXED to the rule by design. A variant that let tuning choose "the tier
     the router itself rates best" picked medium (best on all 3 train sources) and then failed
     on TriviaQA, where medium often runs out of tokens -- see CLAUDE.md, Step 9.
  3. leave-one-source-out (LOSO) tuning: train on 2 of the 3 train sources and validate on
     the third -- a mini "new question type" test built from the TRAIN split only. The score
     used to pick settings = average of LOSO and the usual 80/20 in-distribution validation.
  id_test and ood labels are used ONLY for the final scores, never for choosing settings.

  python ood_router.py            # all lambdas, ~5 minutes
  python ood_router.py --quick    # lambda 0.5 only, 5 seeds
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

from baselines import LAMBDAS, RESULTS_DIR, make_rule, run_all
from linucb import summarize, train
from simulator import TIERS, Table, evaluate

GRID = dict(features=["task", "task+hand", "k8+hand", "dense"], alpha=[0.5, 1.0, 2.0],
            reg=[1.0, 5.0], epochs=[1, 3])
TAUS = [0.0, 0.30, 0.35, 0.40, 0.45]          # 0 = no gate (plain LinUCB on these features)
K_NEAREST = 5
TUNE_SEEDS = 3
N_SEEDS = 20


def familiarity(table, rows, ref_rows, k=K_NEAREST):
    """Average cosine similarity of each query in `rows` to its k most similar queries in `ref_rows`."""
    sims = table.E[rows] @ table.E[ref_rows].T
    if np.intersect1d(rows, ref_rows).size:                 # never count a query as its own neighbour
        sims[rows[:, None] == ref_rows[None, :]] = -1.0
    return np.sort(sims, axis=1)[:, -k:].mean(axis=1)


class GatedRouter:
    """LinUCB's greedy choice for familiar queries, a safe default for unfamiliar ones."""

    def __init__(self, table, agent, cfg, fit_rows, tau, rule):
        self.t, self.X, self.ref, self.tau = table, table.feature_sets[cfg["features"]], fit_rows, tau
        self.theta = agent.theta()
        self.rule = rule

    def choose(self, rows, _X=None):
        rows = np.asarray(rows)
        arms = (self.X[rows] @ self.theta.T).argmax(axis=1)
        if self.tau > 0:
            unfamiliar = familiarity(self.t, rows, self.ref) < self.tau
            arms = np.where(unfamiliar, self.rule(rows, None), arms)
        return arms

    def share_gated(self, rows):
        return float((familiarity(self.t, np.asarray(rows), self.ref) < self.tau).mean()) if self.tau > 0 else 0.0


def _reward(table, rows, arms, lam):
    return table.rewards(rows, lam)[np.arange(len(rows)), arms].mean()


def tune(table, lam, grid=GRID, taus=TAUS, seeds=TUNE_SEEDS):
    """Pick features, LinUCB settings and tau using the TRAIN split only."""
    tr = table.rows("train")
    sources = sorted(set(table.source[tr]))
    rule = make_rule(table)
    gate_opts = list(taus)
    scores = []
    for f, a, reg, ep in itertools.product(grid["features"], grid["alpha"], grid["reg"], grid["epochs"]):
        cfg = dict(features=f, alpha=a, reg=reg, epochs=ep)
        loso = {g: [] for g in gate_opts}
        idv = {g: [] for g in gate_opts}
        for s in range(seeds):
            folds = [(tr[table.source[tr] != h], tr[table.source[tr] == h], loso) for h in sources]
            perm = np.random.default_rng(1000 + s).permutation(tr)
            cut = int(0.8 * len(perm))
            folds.append((perm[:cut], perm[cut:], idv))
            for fit, val, store in folds:
                agent, _ = train(table, fit, lam, cfg, seed=s)
                for tau in gate_opts:
                    router = GatedRouter(table, agent, cfg, fit, tau, rule)
                    store[tau].append(_reward(table, val, router.choose(val), lam))
        for g in gate_opts:
            lo, iv = float(np.mean(loso[g])), float(np.mean(idv[g]))
            scores.append(dict(score=(lo + iv) / 2, loso=lo, id_val=iv, cfg=cfg, tau=g))
    scores.sort(key=lambda z: -z["score"])
    # reference: the rule and the best single tier under the same LOSO / ID-validation protocol
    ref = {}
    for name, pick in (("rule", lambda rows: rule(rows, None)),
                       *[(f"always-{t}", (lambda k: lambda rows: np.full(len(rows), k))(k)) for k, t in enumerate(TIERS)]):
        lo = np.mean([_reward(table, tr[table.source[tr] == h], pick(tr[table.source[tr] == h]), lam) for h in sources])
        iv = np.mean([_reward(table, p[int(0.8 * len(p)):], pick(p[int(0.8 * len(p)):]), lam)
                      for p in (np.random.default_rng(1000 + s).permutation(tr) for s in range(seeds))])
        ref[name] = dict(loso=float(lo), id_val=float(iv), score=float((lo + iv) / 2))
    return scores[0], scores[:5], ref


def run(table, lam, n_seeds=N_SEEDS):
    best, top5, ref = tune(table, lam)
    cfg, tau = best["cfg"], best["tau"]
    rule = make_rule(table)
    tr = table.rows("train")
    evals = {"id_test": [], "ood": []}
    per_source = {"id_test": {}, "ood": {}}
    for s in range(n_seeds):
        agent, _ = train(table, tr, lam, cfg, seed=s)
        router = GatedRouter(table, agent, cfg, tr, tau, rule)
        for split in evals:
            evals[split].append(evaluate(table, router.choose, split, lam))
            rows = table.rows(split)
            R = table.rewards(rows, lam)[np.arange(len(rows)), router.choose(rows)]
            for src in sorted(set(table.source[rows])):
                per_source[split].setdefault(src, []).append(float(R[table.source[rows] == src].mean()))
    gated = {split: router.share_gated(table.rows(split)) for split in evals}
    return dict(config=cfg, tau=tau, tuning=best, top5=top5, tuning_reference=ref,
                id_test=summarize(evals["id_test"]), ood=summarize(evals["ood"]),
                per_source={sp: {k: float(np.mean(v)) for k, v in d.items()} for sp, d in per_source.items()},
                share_sent_to_fallback=gated)


def per_source_baselines(table, lam):
    """Reward per source for the fixed policies (for the breakdown table)."""
    rule = make_rule(table)
    out = {}
    for split in ("id_test", "ood"):
        rows = table.rows(split)
        R = table.rewards(rows, lam)
        picks = {"rule": rule(rows, None), "oracle": R.argmax(axis=1),
                 **{f"always-{t}": np.full(len(rows), k) for k, t in enumerate(TIERS)}}
        for name, arms in picks.items():
            r = R[np.arange(len(rows)), arms]
            out.setdefault(split, {})[name] = {s: float(r[table.source[rows] == s].mean())
                                               for s in sorted(set(table.source[rows]))}
    return out


def plot(results, base, old):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lams = sorted(results)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, split in zip(axes, ("id_test", "ood")):
        series = {
            "new router (step 9)": [results[l][split]["reward"][0] for l in lams],
            "old LinUCB (step 6)": [old[str(l)][split]["reward"][0] if str(l) in old else np.nan for l in lams],
            "rule": [base[l][split]["rule"]["reward"] for l in lams],
            "best single tier": [max(base[l][split][f"always-{t}"]["reward"] for t in TIERS) for l in lams],
        }
        w = 0.2
        for j, (name, ys) in enumerate(series.items()):
            ax.bar(np.arange(len(lams)) + (j - 1.5) * w, ys, w, label=name)
        ax.set_xticks(np.arange(len(lams)), [f"λ={l}" for l in lams])
        ax.set_title(split)
        ax.set_ylabel("average reward (higher is better)")
        ax.set_ylim(min(0, np.nanmin([min(v) for v in series.values()])) - 0.05, 1.0)
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("Old vs new router on familiar (id_test) and new (ood) question types")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "ood_router.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="lambda 0.5 only, 5 seeds")
    args = ap.parse_args()
    lambdas = [0.5] if args.quick else LAMBDAS
    n_seeds = 5 if args.quick else N_SEEDS
    table = Table()
    old_path = os.path.join(RESULTS_DIR, "linucb_results.json")
    old = json.load(open(old_path)) if os.path.exists(old_path) else {}
    t0 = time.time()
    results, base = {}, {}
    for lam in lambdas:
        r = results[lam] = run(table, lam, n_seeds)
        base[lam] = run_all(table, lam, splits=("id_test", "ood"))
        tun = r["tuning"]
        print(f"lambda={lam:<4} chosen {r['config']}  gate tau={r['tau']} (0 = no gate)")
        print(f"            train-only check: LOSO {tun['loso']:.3f} (rule {r['tuning_reference']['rule']['loso']:.3f})"
              f"   ID-val {tun['id_val']:.3f} (rule {r['tuning_reference']['rule']['id_val']:.3f})")
        print(f"            id_test {r['id_test']['reward'][0]:.3f}+/-{r['id_test']['reward'][1]:.3f}   "
              f"ood {r['ood']['reward'][0]:.3f}+/-{r['ood']['reward'][1]:.3f}   "
              f"sent to fallback: id_test {r['share_sent_to_fallback']['id_test']:.0%}, "
              f"ood {r['share_sent_to_fallback']['ood']:.0%}")

    ref = 0.5 if 0.5 in lambdas else lambdas[0]
    for split in ("id_test", "ood"):
        print(f"\n=== {split}, lambda={ref} ===")
        print(f"{'policy':20s} {'acc':>6s} {'cost vs large':>14s} {'reward':>14s}   mix s/m/l")
        rows = [(n, base[ref][split][n]) for n in ("always-small", "always-medium", "always-large",
                                                     "rule", "supervised", "oracle")]
        for name, b in rows:
            mix = "/".join(f"{100 * b['mix'][t]:.0f}" for t in TIERS)
            print(f"{name:20s} {b['accuracy']:6.3f} {b['cost_vs_large']:14.0%} {b['reward']:14.3f}   {mix}")
        for name, r in (("old LinUCB (step 6)", old.get(str(ref), {}).get(split)), ("new router (step 9)", results[ref][split])):
            if r:
                mix = "/".join(f"{100 * r['mix'][t]:.0f}" for t in TIERS)
                print(f"{name:20s} {r['accuracy'][0]:6.3f} {r['cost_vs_large'][0]:14.0%} "
                      f"{r['reward'][0]:8.3f}+/-{r['reward'][1]:.3f}   {mix}")

    ps = per_source_baselines(table, ref)
    print(f"\nreward per source, lambda={ref}:")
    for split in ("id_test", "ood"):
        srcs = list(ps[split]["rule"])
        print(f"  {split:8s} {'':14s} " + " ".join(f"{s:>14s}" for s in srcs))
        for name in ("always-small", "always-medium", "rule", "oracle"):
            print(f"  {'':8s} {name:14s} " + " ".join(f"{ps[split][name][s]:14.3f}" for s in srcs))
        print(f"  {'':8s} {'new router':14s} " + " ".join(f"{results[ref]['per_source'][split][s]:14.3f}" for s in srcs))

    print("\nlambda sweep, reward (higher is better):")
    print(f"  {'split':8s} {'lambda':>6s} {'new router':>14s} {'old LinUCB':>11s} {'best single':>12s} {'rule':>7s} {'oracle':>7s}")
    for split in ("id_test", "ood"):
        for lam in lambdas:
            r, b = results[lam][split], base[lam][split]
            single = max(b[f"always-{t}"]["reward"] for t in TIERS)
            o = old.get(str(lam), {}).get(split, {}).get("reward", [np.nan])[0]
            print(f"  {split:8s} {lam:6.1f} {r['reward'][0]:8.3f}+/-{r['reward'][1]:.3f} {o:11.3f} {single:12.3f} "
                  f"{b['rule']['reward']:7.3f} {b['oracle']['reward']:7.3f}")

    if not args.quick:
        json.dump({str(k): v for k, v in results.items()},
                  open(os.path.join(RESULTS_DIR, "ood_router_results.json"), "w"), indent=1)
        plot(results, base, old)
        print(f"\nsaved results/ood_router_results.json and results/ood_router.png ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
