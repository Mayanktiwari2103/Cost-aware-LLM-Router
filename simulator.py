"""Step 4b: the bandit environment. It plays the role of "the world" for the router.

It holds the FULL outcome table (every tier's quality and cost for every query) but,
like a real deployment, it only ever TELLS the agent the reward of the tier it chose.

    reward = quality - lam * cost_norm - mu * latency_norm      (mu = 0 unless Step 12)
    cost_norm = cost / (average cost of the large tier on the train split of the
                        original 3 sources, config.COST_REF_SOURCES: a fixed unit)

So cost_norm is about 0.09 for small, 0.66 for medium and 1.0 for large, which puts
cost on the same 0..1 scale as quality and makes lam ("lambda") easy to read:
lam = 0 -> only accuracy matters, lam = 1 -> a correct large answer is worth ~0.

Step 12 (latency.py) adds a speed penalty the same way:
    latency_norm = min(seconds, LATENCY_CAP_SECONDS) / (average large-tier seconds on the
                   same reference rows, ~0.99 s)
so small is ~0.25, medium ~0.9 and large ~1.0. The cap stops a few 15-20 s network
hiccups in the log from dominating. mu defaults to 0, so every earlier result is unchanged.

Main pieces
  Table                 loads queries, features, the log, and the excluded ids
  BanditEnv             a shuffled stream of queries; step(arm) -> that arm's reward only
  evaluate(...)         scores a fixed policy on a split (learning off); uses the full
                        table ONLY to measure, e.g. regret against the oracle

Run `python simulator.py` for a quick self-check.
"""
import json
import os
import time

import numpy as np

import config
from features import CLUSTER_KS, load_features, question_text

TIERS = list(config.TIERS)            # ["small", "medium", "large"], cheapest first
EXCLUDED_PATH = os.path.join(config.DATA_DIR, "excluded_ids.json")
HAND_CLIP = 3.0                       # cap for the standardised hand signals in the "task+hand" set
LATENCY_CAP_SECONDS = 5.0             # Step 12: longer waits count as 5 s in the reward (network hiccups)


class Table:
    """Everything the simulator knows. Arrays are indexed [query_row, tier]."""

    def __init__(self):
        queries = [json.loads(l) for l in open(config.QUERIES_PATH, encoding="utf-8")]
        excluded = set(json.load(open(EXCLUDED_PATH))["excluded"]) if os.path.exists(EXCLUDED_PATH) else set()
        queries = [q for q in queries if q["id"] not in excluded]
        xs, fdata = load_features()

        cell = {}
        for l in open(config.LOG_PATH, encoding="utf-8"):
            r = json.loads(l)
            if r["tier"] in TIERS:
                cell[(r["id"], r["tier"])] = r
        missing = [(q["id"], t) for q in queries for t in TIERS if (q["id"], t) not in cell]
        if missing:
            raise SystemExit(f"{len(missing)} (id, tier) cells missing from the log, e.g. {missing[:3]}")

        self.ids = [q["id"] for q in queries]
        self.row = {i: k for k, i in enumerate(self.ids)}
        self.split = np.array([q["split"] for q in queries])
        self.source = np.array([q["source"] for q in queries])
        self.text = [question_text(q["prompt"]) for q in queries]
        self.X = np.stack([xs[i] for i in self.ids]).astype(np.float64)
        # Alternative feature sets the router can be trained on (all fitted on train only):
        #   "dense"     the 14 numbers from features.py
        #   "k6"        bias + one-hot topic group (k-means with 6 groups)
        #   "k6+hand"   bias + one-hot topic group + the 5 hand signals
        pos = {i: k for k, i in enumerate(fdata["ids"])}
        rows = [pos[i] for i in self.ids]
        bias, hand = self.X[:, :1], self.X[:, -5:]
        self.feature_sets = {"dense": self.X}
        for k in CLUSTER_KS:
            onehot = np.eye(k)[fdata[f"cluster_k{k}"][rows]]
            self.feature_sets[f"k{k}"] = np.hstack([bias, onehot])
            self.feature_sets[f"k{k}+hand"] = np.hstack([bias, onehot, hand])
        # Step 9 (ood_router.py), built to carry over to unseen question types:
        #   "task"       bias + 8 task-type shares (similarity to fixed task descriptions)
        #   "task+hand"  same + the 5 hand signals CLIPPED to +/-3 (unclipped, code questions
        #                give has_code = 8, far outside anything seen in training)
        task = fdata["task_probs"][rows].astype(np.float64)
        self.feature_sets["task"] = np.hstack([bias, task])
        self.feature_sets["task+hand"] = np.hstack([bias, task, np.clip(hand, -HAND_CLIP, HAND_CLIP)])
        self.E = fdata["E"][rows].astype(np.float64)          # unit-length sentence embeddings
        self.quality = np.array([[cell[(i, t)]["quality"] for t in TIERS] for i in self.ids])
        self.cost = np.array([[cell[(i, t)]["cost"] for t in TIERS] for i in self.ids])
        ref = (self.split == "train") & np.isin(self.source, config.COST_REF_SOURCES)
        self.cost_scale = self.cost[ref, TIERS.index("large")].mean()   # TRAIN only, fixed unit
        self.latency = np.array([[cell[(i, t)]["latency"] for t in TIERS] for i in self.ids])   # seconds
        self.latency_scale = np.minimum(self.latency[ref, TIERS.index("large")], LATENCY_CAP_SECONDS).mean()
        self.n_excluded = len(excluded)

    def rows(self, split):
        return np.flatnonzero(self.split == split)

    def latency_norm(self, rows):
        return np.minimum(self.latency[rows], LATENCY_CAP_SECONDS) / self.latency_scale

    def rewards(self, rows, lam, mu=0.0):
        """Full reward matrix (rows x tiers). Only evaluate() and the oracle may look at it."""
        R = self.quality[rows] - lam * self.cost[rows] / self.cost_scale
        return R - mu * self.latency_norm(rows) if mu else R


class BanditEnv:
    """Replays one split as a stream. The agent sees x, picks an arm, gets ONE number back."""

    def __init__(self, table, split="train", lam=0.5, seed=0, mu=0.0):
        self.t, self.lam, self.mu = table, lam, mu
        self.order = np.random.default_rng(seed).permutation(table.rows(split))

    def __iter__(self):
        for row in self.order:
            yield row, self.t.X[row]

    def step(self, row, arm):
        """The only feedback the agent ever gets: the reward of the arm it pulled."""
        q, c = self.t.quality[row, arm], self.t.cost[row, arm]
        return q - self.lam * c / self.t.cost_scale - self.mu * self.t.latency_norm(row)[arm]


def evaluate(table, choose, split, lam, X=None, mu=0.0):
    """Score a FIXED policy (no learning) on a split.

    choose(rows, X) -> array of arm indices, one per row. X defaults to the dense features.
    Returns accuracy, cost, reward, regret vs the oracle, tier mix, answer time and decision time.
    mu > 0 adds the Step 12 speed penalty to the reward (answer times are reported either way).
    """
    rows = table.rows(split)
    X = table.X if X is None else X
    start = time.perf_counter()
    arms = np.asarray(choose(rows, X[rows]))
    ms_per_query = 1000 * (time.perf_counter() - start) / len(rows)
    R = table.rewards(rows, lam, mu)
    reward = R[np.arange(len(rows)), arms]
    best = R.max(axis=1)
    large = TIERS.index("large")
    quality, cost = table.quality[rows, arms], table.cost[rows, arms]   # the chosen cell per query
    seconds = table.latency[rows, arms]                                  # logged answer time
    return dict(
        n=len(rows),
        accuracy=float(quality.mean()),
        cost=float(cost.mean()),
        cost_vs_large=float(cost.sum() / table.cost[rows, large].sum()),
        reward=float(reward.mean()),
        regret=float((best - reward).mean()),
        mix={t: float((arms == k).mean()) for k, t in enumerate(TIERS)},
        seconds=float(seconds.mean()),
        seconds_p90=float(np.percentile(seconds, 90)),
        seconds_vs_large=float(seconds.sum() / table.latency[rows, large].sum()),
        ms_per_query=ms_per_query,
    )


def oracle_arms(table, rows, lam, mu=0.0):
    """Best arm per query in hindsight (uses the full table; ties -> cheapest tier)."""
    return table.rewards(rows, lam, mu).argmax(axis=1)


if __name__ == "__main__":
    t = Table()
    print(f"table: {len(t.ids)} queries x {len(TIERS)} tiers (excluded {t.n_excluded}), x has {t.X.shape[1]} numbers")
    print(f"cost_scale (avg large-tier cost on train) = ${t.cost_scale:.6f}")
    norm = (t.cost[t.split == "train"] / t.cost_scale).mean(axis=0)
    print("avg cost_norm per tier on train:", dict(zip(TIERS, np.round(norm, 3))))
    for s in ("train", "id_test", "ood"):
        print(f"  {s:8s} {len(t.rows(s))} queries")
    env = BanditEnv(t, "train", lam=0.5, seed=0)
    row, x = next(iter(env))
    print(f"\nexample step: query {t.ids[row]} ({t.source[row]}), x[:4]={np.round(x[:4], 2)}")
    for k, tier in enumerate(TIERS):
        print(f"  if the agent picks {tier:6s} it is told reward = {env.step(row, k):+.3f}")
    print("  (a real agent picks ONE of these and never sees the other two)")
