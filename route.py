"""Step 11: route ONE question, live. This is the engine behind the demo (app.py).

For any question text it:
  1. turns the text into numbers exactly like training did (embedding -> features)
  2. lets the trained router pick small / medium / large (and shows its reasons)
  3. optionally asks that model on Groq, and reports the answer, cost and time
  4. for questions from our dataset it can also grade the answer and show what
     the other models did (from the saved outcome table, no extra API calls)

Two routers are loaded (both trained on the 5 train sources, settings from results/):
  main   plain LinUCB (linucb.py settings)               -- beat the rule on OOD (0.565)
  safe   LinUCB + familiarity gate (ood_router.py)        -- falls back to the rule when unsure

  python route.py "Who wrote Pride and Prejudice?"          # decision only, no API call
  python route.py "Who wrote Pride and Prejudice?" --live   # also asks the chosen model (needs GROQ_API_KEY)
  python route.py "Who wrote Pride and Prejudice?" --mu 0.25  # speed matters a lot (Step 12)
  python route.py --check                                   # self-test: features match training exactly
"""
import argparse
import hashlib
import json
import os
import re

import numpy as np

import config
from baselines import RESULTS_DIR, rule_tier
from features import (FEATURES_PATH, apply_transform, embed, hand_features, nearest_cluster,
                      task_probs)
from linucb import train
from ood_router import K_NEAREST
from scoring import score
from simulator import HAND_CLIP, TIERS, Table
from test_check import passes_visible_tests, visible_tests

DEMO_LAMBDAS = [0.1, 0.5, 1]
DEMO_MUS = [0, 0.1, 0.25]        # Step 12 speed weight: 0 = ignore time (the Step 8 router)
# Step 13b: questions on which a model was SEEN running out of tokens (in this demo, saved or live).
# Next time the same question comes, that model is skipped. Never pre-filled from the test log.
MEMORY_PATH = os.path.join(config.DATA_DIR, "ran_out_memory.json")
# Step 15: the repairs measured by reformat.py (small's unreadable answers, asked again for the
# final line only). Used for dataset questions in saved mode, so no API call is needed.
REPAIR_PATH = os.path.join(config.DATA_DIR, "reformat_log.jsonl")


def question_key(text):
    return hashlib.sha1(" ".join(text.split()).lower().encode("utf-8")).hexdigest()[:16]
# Our own questions get one short instruction (dataset questions keep their original prompt).
GENERIC_SUFFIX = ("\n\nAnswer concisely. If the question has a short answer, finish with a "
                  "final line exactly like: Answer: <short answer>")
CODE_SUFFIX = "\n\nWrite the complete Python function in a single ```python code block."


def own_prompt(text):
    """Prompt for a typed question: questions with `assert` tests get the code instruction (Step 14)."""
    return text + (CODE_SUFFIX if visible_tests(text) else GENERIC_SUFFIX)


# --------------------------------------------------------------------------- Step 15: unreadable
# A third run-time symptom, alongside "ran out of tokens" (Step 13) and "failed the question's
# tests" (Step 14): the answer cannot be READ at all. The scorer marks such answers wrong even
# when the right letter is sitting in the text -- 141 of small's answers in our log are like this,
# and asking the model again for just the final line fixes 53% of them (reformat.py).
# Deliberately lenient: it only says "unreadable" when there is clearly nothing to extract.
_MCQ_RE = re.compile(r"\b([A-E])\b")
_NUM_RE = re.compile(r"-?\$?\d[\d,]*\.?\d*")
_CODE_RE = re.compile(r"```(?:[a-zA-Z]*)\s*(.*?)```", re.S)


def _tail_after_marker(text):
    """What comes after the LAST 'Answer:' -- the same place scoring.py looks."""
    low = text.lower()
    i = low.rfind("answer:")
    return None if i == -1 else text[i + len("answer:"):].strip()


def _effective_kind(kind, question_text):
    """Dataset questions know their kind; a typed question is 'code' if it shows assert tests."""
    if kind is not None:
        return kind
    return "code" if (question_text and visible_tests(question_text)) else None


def unreadable_reason(answer, kind=None, question_text=None):
    """None if the answer can be read; otherwise a short reason, for showing in the page."""
    if not (answer or "").strip():
        return "empty reply"
    kind = _effective_kind(kind, question_text)
    if kind == "code":
        blocks = _CODE_RE.findall(answer)
        if not blocks:
            return "no code block"
        if not any(("def " in b or "class " in b) for b in blocks):
            return "code block has no def/class"
        return None
    tail = _tail_after_marker(answer)
    if tail is None:
        return "no 'Answer:' line"
    if not tail:
        return "nothing after 'Answer:'"
    if kind == "mcq" and not _MCQ_RE.search(tail):
        return "no A-E letter after 'Answer:'"
    if kind == "numeric" and not _NUM_RE.search(tail):
        return "no number after 'Answer:'"
    return None


def repair_prompt(question_prompt, previous, kind=None, question_text=None, max_prev_chars=1200):
    """Ask the SAME model to restate its own answer properly -- it keeps the thinking it already did.
    The previous answer is trimmed because allam-2-7b has a small (~4k) context window."""
    prev = (previous or "").strip()
    if len(prev) > max_prev_chars:
        prev = prev[:max_prev_chars] + " ...[trimmed]"
    kind = _effective_kind(kind, question_text)
    if kind == "mcq":
        want = "Answer: <a single letter A, B, C, D or E>"
    elif kind == "numeric":
        want = "Answer: <just the number, no units, no words>"
    elif kind == "code":
        want = "the complete function in ONE ```python code block, and nothing else"
    else:
        want = "Answer: <the short answer only, a few words at most>"
    return (f"{question_prompt}\n\n"
            f"Your previous response was:\n\"\"\"\n{prev}\n\"\"\"\n\n"
            f"That response was not in the required format. "
            f"Do not solve it again and do not explain. "
            f"Reply with only {want}")


class Router:
    """Loads the data once, trains the demo routers (a second or two), then routes questions."""

    def __init__(self, lambdas=DEMO_LAMBDAS, mus=DEMO_MUS, seed=0):
        self.t = Table()
        self.params = dict(np.load(FEATURES_PATH, allow_pickle=False))
        self.train_rows = self.t.rows("train")
        self.train_E = self.t.E[self.train_rows]
        lin = json.load(open(os.path.join(RESULTS_DIR, "linucb_results.json")))
        safe = json.load(open(os.path.join(RESULTS_DIR, "ood_router_results.json")))
        self.models = {}          # (router, lam, mu) -> dict(cfg, theta, tau)
        for lam in lambdas:
            for mu in mus:
                for name, res, tau in (("main", lin, 0.0), ("safe", safe, None)):
                    cfg = res[str(lam)]["config"]
                    agent, _ = train(self.t, self.train_rows, lam, cfg, seed=seed, mu=mu)
                    self.models[(name, lam, mu)] = dict(cfg=cfg, theta=agent.theta(),
                                                        tau=res[str(lam)]["tau"] if tau is None else tau)
        # typical answer time per model, from the logged calls (median seconds)
        self.typical_seconds = {k: float(np.median(self.t.latency[:, i])) for i, k in enumerate(TIERS)}
        self.queries = {json.loads(l)["id"]: json.loads(l) for l in open(config.QUERIES_PATH, encoding="utf-8")}
        self.saved = {}           # (id, tier) -> log row (the answers we already paid for)
        for l in open(config.LOG_PATH, encoding="utf-8"):
            r = json.loads(l)
            if r["tier"] in TIERS:
                self.saved[(r["id"], r["tier"])] = r
        self.repairs = {}         # (id, tier) -> reformat.py row (the repairs we already paid for)
        if os.path.exists(REPAIR_PATH):
            for l in open(REPAIR_PATH, encoding="utf-8"):
                r = json.loads(l)
                self.repairs[(r["id"], r.get("tier", "small"))] = r
        self.memory = json.load(open(MEMORY_PATH)) if os.path.exists(MEMORY_PATH) else {}
        large = [r["completion_tokens"] for (i, t), r in self.saved.items() if t == "large"]
        self.avg_large_out = float(np.mean(large))   # for estimating what "large" would have cost

    # ------------------------------------------------------------ text -> numbers
    def feature_sets(self, texts):
        """Same feature sets as simulator.Table.feature_sets, computed for NEW texts."""
        p = self.params
        E = embed(list(texts)).astype(np.float64)
        H = np.array([hand_features(x) for x in texts], dtype=np.float32)
        X = apply_transform(E.astype(np.float32), H, p).astype(np.float64)
        bias, hand = X[:, :1], X[:, -5:]
        out = {"dense": X}
        for k in (4, 6, 8):
            onehot = np.eye(k)[nearest_cluster(E.astype(np.float32), p[f"centroids_k{k}"])]
            out[f"k{k}"] = np.hstack([bias, onehot])
            out[f"k{k}+hand"] = np.hstack([bias, onehot, hand])
        T = task_probs(E.astype(np.float32), p["task_emb"]).astype(np.float64)
        out["task"] = np.hstack([bias, T])
        out["task+hand"] = np.hstack([bias, T, np.clip(hand, -HAND_CLIP, HAND_CLIP)])
        return out, E, T

    # ------------------------------------------------------------ decision
    # ------------------------------------------------------------ failure memory (Step 13b)
    def avoided(self, text):
        return [t for t in self.memory.get(question_key(text), {}).get("tiers", []) if t != "large"]

    def why_avoided(self, text, tier):
        return self.memory.get(question_key(text), {}).get("why", {}).get(tier, "ran out of tokens")

    def remember_ran_out(self, text, tier, why="ran out of tokens"):
        """Remember a model that failed this question (ran out of tokens, failed its tests,
        or wrote something that could not be read even after being asked again)."""
        if tier == "large":
            return
        entry = self.memory.setdefault(question_key(text), {"question": " ".join(text.split())[:120], "tiers": []})
        if tier not in entry["tiers"]:
            entry["tiers"].append(tier)
            entry.setdefault("why", {})[tier] = why
            json.dump(self.memory, open(MEMORY_PATH, "w"), indent=1)

    def forget_all(self):
        self.memory = {}
        if os.path.exists(MEMORY_PATH):
            os.remove(MEMORY_PATH)

    def decide(self, text, lam=0.5, router="main", mu=0):
        m = self.models[(router, lam, mu)]
        fs, E, T = self.feature_sets([text])
        x = fs[m["cfg"]["features"]][0]
        est = m["theta"] @ x                                     # estimated reward per tier
        fam = float(np.sort(self.train_E @ E[0])[-K_NEAREST:].mean())
        rule = rule_tier(text)
        gated = m["tau"] > 0 and fam < m["tau"]
        first = rule if gated else int(est.argmax())
        skipped = self.avoided(text)                 # models seen failing this question before
        tier = first
        if TIERS[first] in skipped:                  # it got stuck here before: the question is hard,
            tier = TIERS.index("large")              # so go up to large (same as the retry safety net)
        names = [str(n) for n in self.params["task_names"]]
        top = sorted(zip(names, T[0]), key=lambda z: -z[1])[:3]
        return dict(tier=TIERS[tier], estimates=dict(zip(TIERS, est.round(3).tolist())),
                    familiarity=round(fam, 3), familiar=fam >= 0.30, gated=bool(gated),
                    rule=TIERS[rule], task_types=[(n, round(float(v), 2)) for n, v in top],
                    features=m["cfg"]["features"], first_choice=TIERS[first],
                    skipped=skipped, skipped_why=self.why_avoided(text, TIERS[first]))

    # ------------------------------------------------------------ asking a model
    @staticmethod
    def has_key():
        return bool(os.environ.get(config.TIERS["small"]["key_env"]))

    def ask(self, tier, prompt, kind=None):
        """Live call on Groq. Returns answer, tokens, cost ($), seconds, finish reason."""
        from generate_log import call_model            # imported here: needs the openai package
        t = config.TIERS[tier]
        cap = config.MAX_OUTPUT_TOKENS_BY_KIND.get(kind, config.MAX_OUTPUT_TOKENS)
        cap = min(cap, t["max_tokens"]) if t.get("max_tokens") else cap
        text, pt, ct, latency, finish = call_model(tier, prompt, cap, attempts=2)
        cost = (pt * t["price_in"] + ct * t["price_out"]) / 1e6
        return dict(tier=tier, answer=text, prompt_tokens=pt, completion_tokens=ct,
                    cost=cost, seconds=latency, finish_reason=finish)

    @staticmethod
    def ran_out(a):
        """Step 13 check, visible at run time without the correct answer: stopped at the token cap."""
        return a.get("finish_reason") == "length"

    @staticmethod
    def test_check(question_text, answer):
        """Step 14: run the `assert` lines shown in the question on the model's code.
        None = the question shows no tests (no check); else dict(passed, n_tests, reason)."""
        res = passes_visible_tests(question_text, answer)
        if res is None:
            return None
        return dict(passed=res[0], n_tests=len(visible_tests(question_text)), reason=res[1])

    @staticmethod
    def unreadable(answer, kind=None, question_text=None):
        """Step 15 check, also visible without the correct answer: nothing can be extracted."""
        return unreadable_reason(answer, kind, question_text)

    def saved_repair(self, qid, tier):
        """The repair reformat.py already paid for, if this answer was one of the 141."""
        r = self.repairs.get((qid, tier))
        if r is None:
            return None
        return dict(tier=tier, answer=r["repair_response"],
                    prompt_tokens=r.get("repair_prompt_tokens", 0),
                    completion_tokens=r.get("repair_completion_tokens", 0),
                    cost=r["repair_cost"], seconds=r.get("repair_latency", 0.0),
                    finish_reason=r.get("finish_reason", "stop"),
                    correct=bool(r["repair_quality"]))

    @staticmethod
    def merge_repair(first, rep):
        """Step 15: the same model was asked again for just the final line. We pay for both calls,
        and keep the second answer. The tier does not change -- this is a repair, not an escalation."""
        return dict(tier=first["tier"], answer=rep["answer"], prompt_tokens=rep["prompt_tokens"],
                    completion_tokens=first["completion_tokens"] + rep["completion_tokens"],
                    cost=first["cost"] + rep["cost"], seconds=first["seconds"] + rep["seconds"],
                    finish_reason=rep["finish_reason"], correct=rep.get("correct"),
                    repaired=True, first_try_cost=first["cost"], repair_cost=rep["cost"],
                    first_answer=first["answer"])

    @staticmethod
    def merge_retry(first, big, why="ran out of tokens"):
        """Step 13/14/15: the routed model failed (ran out of tokens / failed the tests / could not
        be read even after a repair), so large was asked. We pay for every call made."""
        return dict(retried_because=why, tier="large", answer=big["answer"], prompt_tokens=big["prompt_tokens"],
                    completion_tokens=first["completion_tokens"] + big["completion_tokens"],
                    cost=first["cost"] + big["cost"], seconds=first["seconds"] + big["seconds"],
                    finish_reason=big["finish_reason"], correct=big.get("correct"),
                    retried_from=first["tier"], first_cost=first["cost"], first_seconds=first["seconds"],
                    large_cost=big["cost"], large_seconds=big["seconds"],
                    repaired=first.get("repaired", False), repair_cost=first.get("repair_cost", 0.0))

    def estimate_large_cost(self, prompt_tokens):
        """What always-large would roughly have cost (average large answer length from our log)."""
        t = config.TIERS["large"]
        return (prompt_tokens * t["price_in"] + self.avg_large_out * t["price_out"]) / 1e6

    # ------------------------------------------------------------ dataset questions
    def dataset_ids(self, split=None, source=None):
        ids = [i for i in self.t.ids if (split is None or self.t.split[self.t.row[i]] == split)
               and (source is None or self.t.source[self.t.row[i]] == source)]
        return ids

    def question_of(self, qid):
        return self.t.text[self.t.row[qid]]

    def saved_answer(self, qid, tier):
        r = self.saved[(qid, tier)]
        return dict(tier=tier, answer=r["response"], prompt_tokens=r["prompt_tokens"],
                    completion_tokens=r["completion_tokens"], cost=r["cost"], seconds=r["latency"],
                    finish_reason=r["finish_reason"], correct=bool(r["quality"]))

    def grade(self, qid, answer):
        q = self.queries[qid]
        return bool(score(q["kind"], answer, q["gold"]))

    def gold_of(self, qid):
        g = self.queries[qid]["gold"]
        if isinstance(g, dict):
            return "(passes the unit tests)"
        if isinstance(g, list):                   # TriviaQA / NQ: many accepted spellings
            return g[0] if len(g) == 1 else f"{g[0]}  (or one of {len(g) - 1} other accepted spellings)"
        return g


def check(router):
    """Self-test: recomputing features from the question text must give the training features."""
    t = router.t
    fs, _, _ = router.feature_sets(t.text)
    worst = {}
    for name, X in fs.items():
        worst[name] = float(np.abs(X - t.feature_sets[name]).max())
    print("largest difference vs training features (0 = identical):")
    for name, w in worst.items():
        print(f"  {name:10s} {w:.2e}")
    for lam in DEMO_LAMBDAS:
        m = router.models[("main", lam, 0)]
        X = t.feature_sets[m["cfg"]["features"]]
        same = ((fs[m["cfg"]["features"]] @ m["theta"].T).argmax(1) == (X @ m["theta"].T).argmax(1)).mean()
        print(f"  lambda {lam}: router picks the same tier from recomputed features for {same:.1%} of queries")
    # Step 15: the unreadable check must agree with the scorer on every saved answer.
    bad = 0
    for (qid, tier), r in router.saved.items():
        if r["tier"] not in TIERS:
            continue
        kind = router.queries[qid]["kind"]
        if unreadable_reason(r["response"], kind) is not None and float(r["quality"]) >= 1.0:
            bad += 1
    print(f"  unreadable check: {bad} answers called unreadable although the scorer gave full marks "
          f"(should be 0)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--mu", type=float, default=0, choices=DEMO_MUS, help="speed weight (Step 12)")
    ap.add_argument("--router", default="main", choices=["main", "safe"])
    ap.add_argument("--live", action="store_true", help="also ask the chosen model on Groq")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    r = Router()
    if args.check:
        check(r)
        return
    if not args.question:
        ap.error("give a question, or --check")
    d = r.decide(args.question, args.lam, args.router, args.mu)
    print(json.dumps(d, indent=1))
    if args.live:
        if not r.has_key():
            raise SystemExit("GROQ_API_KEY is not set in this terminal (export it first).")
        a = r.ask(d["tier"], args.question + GENERIC_SUFFIX)
        reason = unreadable_reason(a["answer"], None, args.question)
        if reason:
            print(f"\n[{a['tier']}] answer could not be read ({reason}); asking again for the final line...")
            rep = r.ask(d["tier"], repair_prompt(args.question, a["answer"], None, args.question))
            a = Router.merge_repair(a, rep)
        print(f"\n[{a['tier']}] {a['seconds']:.2f}s  ${a['cost']:.6f}  "
              f"(always-large estimate ${r.estimate_large_cost(a['prompt_tokens']):.6f})\n{a['answer']}")


if __name__ == "__main__":
    main()