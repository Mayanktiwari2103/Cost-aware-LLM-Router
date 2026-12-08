"""Step 1: EXTEND the existing data/queries.jsonl (keeps all current rows and ids).

What it does
  1. Backs up your current file to data/queries_v1.jsonl (only once).
  2. Adds `domain` and `split` to every existing row:
       arc_easy, mmlu, gsm8k  -> 70% `train`, 30% `id_test`  (stratified per source)
       arc_challenge          -> `ood`
  3. Adds new OOD rows:
       mbpp      (Python code, 150 tasks)       kind = "code"
       triviaqa  (general questions, 150)        kind = "qa"
  4. Writes the extended file back to data/queries.jsonl.

Needs: pip install datasets   (internet for the two new downloads)
Run:   python extend_dataset.py
Safe to re-run: it skips sources that are already present.
"""
import json
import os
import random
import shutil
from collections import Counter

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PATH = os.path.join(DATA_DIR, "queries.jsonl")
BACKUP = os.path.join(DATA_DIR, "queries_v1.jsonl")

SEED = 42
TRAIN_SOURCES = ["arc_easy", "mmlu", "gsm8k"]
TRAIN_FRAC = 0.7
N_MBPP = 150
N_QA = 150

DOMAIN = {"arc_easy": "science", "arc_challenge": "science", "mmlu": "knowledge",
          "gsm8k": "math", "mbpp": "code", "triviaqa": "general_qa"}

QA_SUFFIX = ("\n\nAnswer with a short phrase (no explanation needed), then finish with a "
             "final line exactly like: Answer: <short answer>")
CODE_SUFFIX = ("\n\nWrite the complete Python function in a single ```python code block. "
               "Keep any explanation very short.")


def rng(tag):
    return random.Random(f"{SEED}-{tag}")


def sample(ds, n, tag):
    idx = list(range(len(ds)))
    rng(tag).shuffle(idx)
    return [ds[i] for i in idx[:n]]


# ---------- new-source row builders (pure functions) ----------
def make_mbpp(r):
    text = (r.get("text") or r.get("prompt") or "").strip()
    tests = list(r["test_list"])
    setup = r.get("test_setup_code") or "\n".join(r.get("test_imports") or [])
    prompt = text + "\n\nYour code should pass these tests:\n" + "\n".join(tests) + CODE_SUFFIX
    return dict(source="mbpp", kind="code", prompt=prompt, gold={"tests": tests, "setup": setup})


def make_triviaqa(r):
    a = r["answer"]
    aliases = list(dict.fromkeys([a["value"]] + list(a.get("aliases", []))))
    return dict(source="triviaqa", kind="qa", prompt=r["question"].strip() + QA_SUFFIX, gold=aliases)


def load_mbpp(n):
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
    return [make_mbpp(r) for r in sample(ds, n, "mbpp")]


def load_triviaqa(n):
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    return [make_triviaqa(r) for r in sample(ds, n, "triviaqa")]


# ---------- extension logic ----------
def extend(rows, new_by_source):
    """rows: existing rows (dicts). new_by_source: {source: [rows without id/domain/split]}."""
    # 1) add domain + split to existing rows
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    for src, items in by_src.items():
        for r in items:
            r["domain"] = DOMAIN[src]
        if src in TRAIN_SOURCES:
            order = list(range(len(items)))
            rng("split-" + src).shuffle(order)
            train_idx = set(order[: int(round(len(items) * TRAIN_FRAC))])
            for i, r in enumerate(items):
                r["split"] = "train" if i in train_idx else "id_test"
        else:
            for r in items:
                r["split"] = "ood"

    # 2) append new OOD rows (skip sources already present)
    for src, items in new_by_source.items():
        if src in by_src:
            print(f"  {src} already present, skipping")
            continue
        for i, r in enumerate(items):
            rows.append(dict(id=f"{src}_{i:04d}", source=src, domain=DOMAIN[src],
                             kind=r["kind"], prompt=r["prompt"], gold=r["gold"], split="ood"))

    # 3) uniform field order
    keys = ["id", "source", "domain", "kind", "prompt", "gold", "split"]
    return [{k: r[k] for k in keys} for r in rows]


def summarize(rows):
    print(f"\ntotal queries: {len(rows)}")
    counts = Counter((r["split"], r["source"]) for r in rows)
    for (split, src), c in sorted(counts.items()):
        print(f"  {split:8s} {src:14s} {c}")


def main():
    if not os.path.exists(PATH):
        raise SystemExit(f"Cannot find {PATH}. Run this script from the llm-router folder.")
    rows = [json.loads(l) for l in open(PATH, encoding="utf-8")]
    have = {r["source"] for r in rows}
    print(f"loaded {len(rows)} existing queries from {PATH}")

    if not os.path.exists(BACKUP):
        shutil.copyfile(PATH, BACKUP)
        print(f"backed up original to {BACKUP}")

    new = {}
    if "mbpp" not in have:
        print("downloading MBPP ...")
        new["mbpp"] = load_mbpp(N_MBPP)
    if "triviaqa" not in have:
        print("downloading TriviaQA ...")
        new["triviaqa"] = load_triviaqa(N_QA)

    out = extend(rows, new)
    with open(PATH, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out)} queries to {PATH}")
    summarize(out)

    for src in ("mbpp", "triviaqa"):
        ex = next((r for r in out if r["source"] == src), None)
        if ex:
            print(f"\n--- example {src} ({ex['id']}) ---\n{ex['prompt']}\n\ngold: {ex['gold']}")


if __name__ == "__main__":
    main()