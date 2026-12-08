"""Step 10: give the router more VARIETY to learn from (what the routing papers recommend).

Why: the router trained on only 3 question types (science MCQ, exam MCQ, math). It had never
seen a programming task or an open "who/what/where" question, so on the OOD sources (MBPP code,
TriviaQA) it could only tie the hand rule. BaRP (arXiv 2510.07429) trains on 5 task types,
including Natural Questions, and tests on unseen ones (MBPP, HotpotQA); RouterXBench
(2602.11877) finds that training-data diversity matters most for OOD.

What it adds (as new TRAIN sources, split 70% train / 30% id_test like the others):
  humaneval  100 Python tasks (OpenAI HumanEval), kind = "code", scored by HumanEval's own tests
  nq_open    150 open questions (Natural Questions, open version), kind = "qa", alias match

The OOD sources stay untouched and UNSEEN: MBPP is a different code benchmark (short task text
+ asserts) than HumanEval (function signature + docstring); TriviaQA questions are trivia-quiz
style, NQ questions are real Google search queries. Same relationship as BaRP's NQ -> HotpotQA.

  python add_train_sources.py            # backs up queries.jsonl once, then appends
  python add_train_sources.py --dry-run  # download + show examples, write nothing
Safe to re-run: sources already present are skipped. Needs internet (Hugging Face) once.
"""
import argparse
import json
import os
import random
import re
import shutil
from collections import Counter

import config

SEED = config.SEED
TRAIN_FRAC = 0.7
N_HUMANEVAL = 100
N_NQ = 150
BACKUP = os.path.join(config.DATA_DIR, "queries_v2_before_new_train_sources.jsonl")

# Same instruction paragraphs as extend_dataset.py, so prompts look like the existing rows
# (features.py strips this last paragraph and only looks at the question itself).
QA_SUFFIX = ("\n\nAnswer with a short phrase (no explanation needed), then finish with a "
             "final line exactly like: Answer: <short answer>")
CODE_SUFFIX = ("\n\nWrite the complete Python function in a single ```python code block. "
               "Keep any explanation very short.")


def sample(ds, n, tag):
    idx = list(range(len(ds)))
    random.Random(f"{SEED}-{tag}").shuffle(idx)
    return [ds[i] for i in idx[:n]]


def make_humaneval(r):
    """Prompt = the function signature + docstring. Tests = HumanEval's check() function.
    setup = the original stub: it defines any helper functions the task relies on (a function
    with only a docstring is valid Python); the model's own function then replaces the stub."""
    stub = r["prompt"]
    prompt = f"Complete this Python function `{r['entry_point']}`:\n\n```python\n{stub.strip()}\n```" + CODE_SUFFIX
    tests = [r["test"], f"check({r['entry_point']})"]
    return dict(kind="code", prompt=prompt, gold={"tests": tests, "setup": stub})


def make_nq(r):
    q = r["question"].strip()
    q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
    aliases = list(dict.fromkeys(a.strip() for a in r["answer"] if a.strip()))
    return dict(kind="qa", prompt=q + QA_SUFFIX, gold=aliases)


SOURCES = {
    # source: (domain, loader args, builder, n)
    "humaneval": ("code", ("openai/openai_humaneval", None, "test"), make_humaneval, N_HUMANEVAL),
    "nq_open": ("general_qa", ("google-research-datasets/nq_open", None, "validation"), make_nq, N_NQ),
}


def build(src):
    from datasets import load_dataset
    domain, (name, cfg, split), make, n = SOURCES[src]
    ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
    items = [make(r) for r in sample(ds, n, src)]
    order = list(range(len(items)))
    random.Random(f"{SEED}-split-{src}").shuffle(order)
    train_idx = set(order[: int(round(len(items) * TRAIN_FRAC))])
    return [dict(id=f"{src}_{i:04d}", source=src, domain=domain, kind=it["kind"], prompt=it["prompt"],
                 gold=it["gold"], split="train" if i in train_idx else "id_test")
            for i, it in enumerate(items)]


def check_reference_solutions(rows, raw_by_id):
    """HumanEval ships a correct solution per task: it must pass our scorer (proves the tests run)."""
    from scoring import run_code
    bad = []
    for r in rows:
        sol = raw_by_id[r["id"]]
        resp = "```python\n" + sol + "\n```"
        s, why = run_code(resp, r["gold"], timeout=config.CODE_TIMEOUT_SECONDS)
        if s != 1.0:
            bad.append((r["id"], why))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(config.QUERIES_PATH, encoding="utf-8")]
    have = {r["source"] for r in rows}
    print(f"loaded {len(rows)} existing queries")

    new = []
    for src in SOURCES:
        if src in have:
            print(f"  {src} already present, skipping")
            continue
        print(f"downloading {src} ...")
        new += build(src)

    # self-check: HumanEval reference solutions must pass the scorer
    he = [r for r in new if r["source"] == "humaneval"]
    if he:
        from datasets import load_dataset
        ds = load_dataset("openai/openai_humaneval", split="test")
        picked = sample(ds, N_HUMANEVAL, "humaneval")
        raw = {f"humaneval_{i:04d}": p["prompt"] + p["canonical_solution"] for i, p in enumerate(picked)}
        bad = check_reference_solutions(he, raw)
        print(f"HumanEval reference solutions passing our scorer: {len(he) - len(bad)}/{len(he)}")
        for b in bad:
            print("   FAIL", b)
        if bad:
            raise SystemExit("some reference solutions fail; not writing anything")
    nq = [r for r in new if r["source"] == "nq_open"]
    if nq:
        print(f"NQ rows with at least one gold answer: {sum(bool(r['gold']) for r in nq)}/{len(nq)}")

    counts = Counter((r["split"], r["source"]) for r in new)
    for (split, src), c in sorted(counts.items()):
        print(f"  new {split:8s} {src:10s} {c}")
    for src in SOURCES:
        ex = next((r for r in new if r["source"] == src), None)
        if ex:
            print(f"\n--- example {ex['id']} ({ex['split']}) ---\n{ex['prompt']}\n\ngold: "
                  f"{ex['gold'] if src != 'humaneval' else str(ex['gold']['tests'])[:200] + ' ...'}")

    if args.dry_run or not new:
        print("\n(dry run: nothing written)" if args.dry_run else "\nnothing to add")
        return
    if not os.path.exists(BACKUP):
        shutil.copyfile(config.QUERIES_PATH, BACKUP)
        print(f"\nbacked up the current file to {BACKUP}")
    with open(config.QUERIES_PATH, "a", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r) + "\n")
    print(f"appended {len(new)} queries -> {config.QUERIES_PATH} (now {len(rows) + len(new)})")


if __name__ == "__main__":
    main()
