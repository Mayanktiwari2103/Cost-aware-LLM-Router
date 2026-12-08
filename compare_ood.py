"""Step 10b: far-OOD vs near-OOD, side by side (for the write-up).

  far-OOD   = Step 9 run: router trained on 3 sources (arc_easy, mmlu, gsm8k), so code and
              open questions are task types it NEVER saw (results/v1_three_train_sources/)
  near-OOD  = Step 10 run: also trained on HumanEval (code) and NQ (open questions), so
              MBPP and TriviaQA are NEW DATASETS of task types it has seen (results/)
The OOD test set (arc_challenge, MBPP, TriviaQA) and the reward unit are identical in both,
so the numbers compare directly. Nothing is re-trained here: it only reads saved results.

  python compare_ood.py      # prints the table, saves results/far_vs_near_ood.png
"""
import json
import os

import numpy as np

from baselines import LAMBDAS, RESULTS_DIR, run_all
from simulator import TIERS, Table

RUNS = {"far-OOD (3 train sources)": os.path.join(RESULTS_DIR, "v1_three_train_sources"),
        "near-OOD (5 train sources)": RESULTS_DIR}
ROUTERS = {"plain LinUCB": "linucb_results.json", "safe router": "ood_router_results.json"}


def main():
    table = Table()
    base = {lam: run_all(table, lam, splits=("ood",))["ood"] for lam in LAMBDAS}
    res = {run: {name: json.load(open(os.path.join(d, f))) for name, f in ROUTERS.items()}
           for run, d in RUNS.items()}

    print("OOD reward at lambda 0.5 (higher is better)   [accuracy, cost as % of always-large]")
    b = base[0.5]
    for name in ("rule", "always-small", "always-medium", "oracle"):
        print(f"  {name:28s} {b[name]['reward']:.3f}          [{b[name]['accuracy']:.2f}, {b[name]['cost_vs_large']:.0%}]")
    for run in RUNS:
        for name in ROUTERS:
            r = res[run][name]["0.5"]["ood"]
            print(f"  {name + ', ' + run:46s} {r['reward'][0]:.3f}+/-{r['reward'][1]:.3f}  "
                  f"[{r['accuracy'][0]:.2f}, {r['cost_vs_large'][0]:.0%}]")

    print("\nOOD reward across lambda:")
    hdr = ["rule", "best single"] + [f"{n[:5]}/{r.split()[0]}" for r in RUNS for n in ROUTERS]
    print(f"  {'lambda':>6s} " + " ".join(f"{h:>12s}" for h in hdr))
    for lam in LAMBDAS:
        single = max(base[lam][f"always-{t}"]["reward"] for t in TIERS)
        vals = [base[lam]["rule"]["reward"], single] + [res[r][n][str(lam)]["ood"]["reward"][0]
                                                         for r in RUNS for n in ROUTERS]
        print(f"  {lam:6.1f} " + " ".join(f"{v:12.3f}" for v in vals))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    groups = list(RUNS)
    w = 0.35
    for j, name in enumerate(ROUTERS):
        ys = [res[r][name]["0.5"]["ood"]["reward"][0] for r in groups]
        es = [res[r][name]["0.5"]["ood"]["reward"][1] for r in groups]
        ax.bar(np.arange(len(groups)) + (j - 0.5) * w, ys, w, yerr=es, capsize=4, label=name)
    ax.axhline(b["rule"]["reward"], color="green", ls="--", lw=1.2, label=f"rule ({b['rule']['reward']:.3f})")
    ax.axhline(b["always-small"]["reward"], color="gray", ls=":", lw=1.2,
               label=f"best single model ({b['always-small']['reward']:.3f})")
    ax.set_xticks(np.arange(len(groups)), ["far-OOD\n(code & open Qs never trained on)",
                                           "near-OOD\n(trained on HumanEval + NQ)"])
    ax.set_ylim(0.40, 0.60)
    ax.set_ylabel("OOD reward at λ=0.5 (higher is better)")
    ax.set_title("Unseen test sets: arc_challenge, MBPP, TriviaQA (20 seeds)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "far_vs_near_ood.png"), dpi=150)
    print("\nsaved results/far_vs_near_ood.png")


if __name__ == "__main__":
    main()
