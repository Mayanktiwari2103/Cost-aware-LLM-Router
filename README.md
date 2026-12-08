# Cost-aware LLM routing with a contextual bandit

A router that reads a question and picks the cheapest of three LLMs likely to answer it
correctly, learned from bandit feedback. Trained and evaluated on 1,544 benchmark questions
with a real cost model, tested on three datasets it never saw, and compared against
always-small / always-medium / always-large, a hand-written rule, a full-information
supervised classifier, and the oracle.

On unseen datasets at the quality-first setting, the router plus a verification cascade is
**more accurate than the largest model while spending 17% less than it**.

---

## Headline results

Unseen datasets (OOD: ARC-Challenge, MBPP, TriviaQA), 20 training seeds, cost shown relative
to always calling the largest model.

| Policy | Accuracy | Cost | Reward (λ=0.1) |
|---|---|---|---|
| always-small | 0.528 | 7% | 0.519 |
| always-medium | 0.856 | 67% | 0.776 |
| always-large | 0.924 | 100% | 0.804 |
| hand-written rule | 0.740 | 32% | — |
| **router (LinUCB)** | 0.904 | 71% | 0.818 |
| **router + cascade** | **0.928** | 83% | **0.828** |
| oracle (cheats) | 0.950 | 32% | 0.912 |

The router + cascade beats always-large in **20 out of 20 seeds**.

At the balanced setting (λ=0.5) the router scores **0.565 ± 0.007** on OOD against the hand
rule's 0.545 and the best single tier's 0.485 — it beats the rule in 18 of 20 seeds. The
cascade is *not* worth it at that setting; see "When cascading pays" below.

---

## The problem

Calling a large model on every query is wasteful: most questions are answered correctly by a
model costing a fraction as much. Static rules (prompt length, keyword matching) misjudge
difficulty. The question is whether a policy can learn, from outcomes alone, which model each
query needs.

### Formulation: contextual bandit

| Element | Definition |
|---|---|
| Context | Question features: 8 PCA components of a MiniLM sentence embedding + 5 hand signals, or one-hot topic clusters, or task-type similarities |
| Action | small / medium / large |
| Reward | `quality − λ · cost_norm` (optionally `− μ · latency_norm`) |
| Feedback | Only the chosen arm's reward is revealed |
| Agent | LinUCB (disjoint, Sherman–Morrison updates), greedy at test time |

`λ` is the exchange rate between being right and spending money: it says how many correct
answers one large call is worth. All results are reported across a λ sweep rather than at a
single setting.

`cost_norm` divides by the average large-model cost on the training sources, so a large call
costs about 1 unit. Small is 0.10 and medium is 0.64.

### Why a bandit and not supervised learning

The outcome table is collected offline once, but the agent is trained as if online: it sees
one question, picks one model, and is told only that model's reward. It never sees what the
other two would have done. A supervised classifier trained with *full* information is included
as a baseline — it barely beats always-medium in-distribution and loses to the hand rule
out-of-distribution, which is the point.

---

## The three tiers

All on Groq's free plan. Tiers are ordered by **price**, not by quality or parameter count.

| Tier | Model | Price in / out per 1M tokens | Accuracy (all 1,544) |
|---|---|---|---|
| small | `allam-2-7b` | $0.05 / $0.08 — **see caveat** | 0.51 |
| medium | `openai/gpt-oss-20b` | $0.075 / $0.30 | 0.84 |
| large | `openai/gpt-oss-120b` | $0.15 / $0.60 | 0.89 |

**Price caveat:** Groq publishes no price for `allam-2-7b`. The repository uses a stand-in rate
from a comparable 8B model. Every cost figure depends on it. The medium and large prices were
taken from third-party pages dated October 2026 and should be re-verified before being quoted.

**The tiers are not nested in quality.** Medium beats large on MBPP and TriviaQA, and medium
sometimes costs *more* than large because it writes longer answers. Routing is therefore partly
model specialisation, not only difficulty estimation.

---

## Dataset

1,550 questions from 8 sources, each run through all three tiers once to build the outcome
table (`data/log.jsonl`). 6 questions with verified-wrong gold labels are excluded, leaving
**1,544** usable.

| Split | Sources | n |
|---|---|---|
| train | arc_easy, mmlu, gsm8k, humaneval, nq_open | 729 |
| id_test | held-out 30% of the same sources | 315 |
| ood | arc_challenge, mbpp, triviaqa — never seen in training | 500 |

Per-source accuracy (small / medium / large):

| Source | small | medium | large |
|---|---|---|---|
| arc_easy | 0.76 | 0.98 | 0.99 |
| arc_challenge | 0.69 | 0.96 | 0.97 |
| triviaqa | 0.57 | 0.67 | 0.83 |
| gsm8k | 0.55 | 0.95 | 0.97 |
| mmlu | 0.52 | 0.83 | 0.89 |
| mbpp | 0.27 | 0.90 | 0.95 |
| humaneval | 0.25 | 0.97 | 0.99 |
| nq_open | 0.17 | 0.27 | 0.40 |

Scoring is strict and identical for all three tiers: the model must end with `Answer: <x>`;
code is graded by running the dataset's unit tests in a sandboxed subprocess.

---

## Generalisation: training diversity is what makes a learned router transfer

The first version trained on only three sources (ARC-Easy, MMLU, GSM8K). On unseen datasets
it **lost to the hand rule** — 0.470 against 0.545 — because its hand-crafted signals exploded
on question types it had never seen.

Two fixes were tried:

1. **A familiarity gate** (`ood_router.py`): measure similarity to the nearest training
   questions and fall back to the hand rule when a question looks unfamiliar. Settings chosen
   by leave-one-source-out validation on the training sources only. This brought OOD up to a
   tie with the rule (0.546) and never fell below it.
2. **More diverse training data** (`add_train_sources.py`): add HumanEval (code) and NQ-open
   (open QA) to training. The plain router then reached **0.565**, beating the rule outright.

Both are reported as a trade-off: the gated router is never worse than the rule; the plain
router is much worse when a question type is genuinely new, but better once training covers
it. This matches what the routing literature claims about training-mix diversity, and it is
tested here against a baseline — a hand-written rule — that those papers do not include.

---

## The cascade: giving the router a second chance

A cascade calls a model, looks for a **visible sign** the answer is broken, and if it sees one
either repairs the answer cheaply or escalates to a bigger model, paying for every call.

Nothing in the cascade uses the answer key. Only three signals are visible at run time:

| Signal | What it catches | Where it fires |
|---|---|---|
| `finish_reason == "length"` | the model spent its whole budget thinking and returned nothing | mostly medium (72 of 82 cases) |
| answer cannot be parsed | no `Answer:` line, no letter where a letter was needed, no code block | mostly small (141 cases) |
| fails the question's own `assert` tests | wrong code | MBPP only |

### How much failure is even detectable

`symptoms.py` measures this, and it is the ceiling on everything a cascade can do:

| Tier | Wrong answers | Visibly broken | Recall | Precision |
|---|---|---|---|---|
| small | 756 | 141 | 18.7% | 100% |
| medium | 251 | 83 | 33.1% | 100% |
| large | 167 | 5 | 3.0% | 100% |

Precision is 100% — no escalation ever replaces a correct answer — but **four out of five of
small's mistakes are invisible**. Recall also varies enormously by source: 58% on ARC-Easy
down to 0.9% on MBPP. Where a mistake cannot be detected, a cheap first attempt is an
unrecoverable loss, which is why the right *entry* tier differs by task type.

### Repair before escalate

Most of small's detectable failures are formatting, not reasoning: 103 answers with no
`Answer:` line and 35 with no letter after it. `reformat.py` asks the same model to restate its
own answer in the required format — one extra cheap call, no bigger model.

**75 of 141 recovered (53.2%)**, at **$0.000034 per answer recovered** versus about $0.000146
for a large call. The recovery rate splits cleanly by task:

| Source | Recovered |
|---|---|
| triviaqa | 90% |
| arc_easy | 79% |
| mmlu | 61% |
| arc_challenge | 48% |
| nq_open | 38% |
| gsm8k | **9%** |

Knowledge questions repair, because the answer was already in the text. Multi-step maths does
not, because there was nothing to restate. As far as we know this split — distinguishing
*"it didn't know"* from *"it knew but wrote it wrong"* — is not reported in the routing papers
we compared against, which only ever escalate.

### When cascading pays

Cascading always trades money for accuracy. On OOD, adding escalation to always-medium buys
+0.054 accuracy for +0.19 cost units, so it is worth it exactly while

```
λ < 0.054 / 0.19 ≈ 0.28
```

Below that break-even it is a clear win; above it, a clear loss. In-distribution the router +
cascade wins at **every** λ tested (18–20 seeds out of 20), because id_test escalates on only
1–2% of questions — its one code source, HumanEval, hides its tests so nothing is detectable.
OOD escalates on 3–23%, because MBPP shows its tests.

### A negative result, reported

The router was also retrained on a reward reflecting the *whole cascade chain*, so it could
learn to start cheaply where mistakes are recoverable and start higher where they are not. It
**did** learn that — at λ=0.5 its entry mix shifted from 42% to 56% small — but the reward did
not improve over simply bolting the cascade onto the existing router (0.828 vs 0.827 at λ=0.1).
The benefit of cascading here is mechanical, not a routing-policy effect. Hyperparameters were
deliberately not re-tuned for the cascade reward, which handicaps this comparison.

---

## Other experiments

- **Latency as a third objective** (`latency.py`): `reward = quality − λ·cost − μ·time`. Gives a
  smooth accuracy-versus-time dial; useful up to about μ=0.25, beyond which the router collapses
  to always-small and the routing adds nothing.
- **On-the-job learning** (`adapt.py`): keeping LinUCB learning on the OOD stream. Once trained
  on diverse data it adds nothing within 500 queries and exploration costs money (α=2 → 0.530,
  α=0 → 0.565). It helped only when the router was poorly matched to begin with.
- **Failure memory** (demo): once a model is *seen* failing a specific question, it is skipped
  for that exact question next time.

---

## Limitations

- Benchmark questions, not real traffic. Single-answer tasks only; no open-ended prompts that
  would need an LLM judge.
- Bandit feedback is simulated by replaying a fixed outcome table collected offline.
- The small tier's price is a **stand-in** (see above); all cost figures inherit that
  uncertainty. Costs use list prices, not money actually paid (the free tier was used).
- **MBPP's visible tests are the same tests used for grading**, so the test-check results are a
  best case. They are reported separately and never mixed into the main tables.
- Strict scoring penalises small's formatting far more than the larger models'. Part of what
  the router learned to avoid is a prompt-formatting weakness, not a capability gap — the
  repair experiment quantifies this at 75 questions.
- Latency is whole-request wall time on a free plan, one run per cell; indicative only.
- Only three models from one provider; "large" is not strictly better than "medium".
- Label noise remains in the benchmarks; 6 verified-wrong items were excluded, 8 ambiguous ones
  were kept with notes.

---

## Reproducing

Everything except the live demo runs offline from the committed outcome table. **No API key and
no API calls are needed.**

```bash
python -m pip install -r requirements.txt

python features.py        # embeddings -> features (writes data/features.npz)
python baselines.py       # always-X, random, rule, supervised, oracle
python linucb.py          # tune, train, evaluate; ID and OOD tables, plots
python ood_router.py      # task features + familiarity gate + LOSO tuning
python adapt.py           # online learning on the OOD stream
python latency.py         # the speed-weight sweep
python retry.py           # escalate when the model runs out of tokens
python test_check.py      # run MBPP's visible tests on the saved code
python symptoms.py        # how much failure is detectable at all
python cascade.py         # cascade mechanics, fixed policies, oracle
python cascade2.py        # the learned entry-tier router
```

Rebuilding the outcome table from scratch *does* need a Groq key and takes a couple of days on
the free tier's daily token cap:

```bash
export GROQ_API_KEY="..."        # PowerShell: $env:GROQ_API_KEY="..."
python generate_log.py           # resumable; re-run until complete
python summarize_log.py
```

### Live demo

```bash
export GROQ_API_KEY="..."
streamlit run app.py
```

Type any question or pick one from the dataset. The page shows which model the router chose and
why, the answer, what it cost, what always-large would have cost, and the cascade firing when a
symptom appears. Without a key it still runs on the saved answers.

---

## Files

| File | Purpose |
|---|---|
| `config.py` | tiers, prices, token caps, pacing, paths |
| `extend_dataset.py`, `add_train_sources.py` | build and extend the question set |
| `check_dataset.py`, `validate_scoring.py` | offline checks on the data and the scorer |
| `scoring.py` | grading: mcq, numeric, qa (alias match), code (sandboxed unit tests) |
| `generate_log.py` | builds the outcome table; paced, resumable, per-tier daily caps |
| `summarize_log.py`, `inspect_failures.py` | accuracy, cost, headroom, failure inspection |
| `features.py` | question → features; PCA, topic clusters, task-type similarities |
| `simulator.py` | outcome table, reward, bandit environment, `evaluate`, oracle |
| `baselines.py` | always-X, random, hand rule, supervised classifier, oracle |
| `linucb.py` | LinUCB, tuning, training, ID/OOD evaluation, plots |
| `ood_router.py` | task features + familiarity gate + leave-one-source-out tuning |
| `adapt.py`, `latency.py` | online adaptation; the speed-weight sweep |
| `retry.py`, `test_check.py` | escalate on token exhaustion; run MBPP's visible tests |
| `symptoms.py` | how much model failure is detectable without the answer key |
| `reformat.py` | the repair experiment (the only script here that makes API calls) |
| `cascade.py`, `cascade2.py` | cascade policies; the learned entry-tier router |
| `compare_ood.py` | far-OOD (3 training sources) vs near-OOD (5) |
| `route.py`, `app.py` | the live demo engine and Streamlit page |

Data in `data/`: `queries.jsonl` (the questions), `log.jsonl` (the outcome table — one row per
question per tier), `reformat_log.jsonl` (the repair results), `excluded_ids.json`.

---

## Related work

| Paper | arXiv | Relevance |
|---|---|---|
| RouteLLM | 2406.18665 | supervised routers, strong vs weak model |
| PILOT | 2508.21141 | contextual bandit routing under a budget; closest to this project |
| BaRP — Learning to Route LLMs from Bandit Feedback | 2510.07429 | bandit-feedback routing, held-out OOD tasks |
| RouterBench | 2403.12031 | benchmark of precomputed routing outcomes |
| Towards Fair and Comprehensive Evaluation of Routers | 2602.11877 | argues for OOD evaluation; diverse training mixes help |
| FrugalGPT | 2305.05176 | LLM cascades with a learned verifier |
| RouterDC, GraphRouter | 2409.19886, 2410.03834 | learned routers used as baselines in the above |

Numbers are **not** comparable across these benchmarks — different model pools and very
different price spreads. Only relative yardsticks and experimental rigour should be compared.
