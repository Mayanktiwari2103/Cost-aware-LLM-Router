"""Step 2: build data/queries.jsonl from public benchmarks (needs internet + `datasets`).

Each line: {id, source, kind, prompt, gold}
  kind = "mcq" (gold is a letter) or "numeric" (gold is a number string)
"""
import json
import os
import random

from datasets import load_dataset

import config

random.seed(config.SEED)

MCQ_SUFFIX = "\n\nThink briefly, then finish with a final line exactly like: Answer: <letter>"
NUM_SUFFIX = "\n\nThink step by step, then finish with a final line exactly like: Answer: <number>"
LETTERS = "ABCDE"


def fmt_mcq(question, choices):
    lines = [f"{LETTERS[i]}. {c}" for i, c in enumerate(choices)]
    return question.strip() + "\n\n" + "\n".join(lines) + MCQ_SUFFIX


def sample(ds, n):
    idx = list(range(len(ds)))
    random.shuffle(idx)
    return [ds[i] for i in idx[:n]]


def load_arc(name, source, n):
    ds = load_dataset("allenai/ai2_arc", name, split="test")
    out = []
    for r in sample(ds, n):
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        gold = LETTERS[labels.index(r["answerKey"])]
        out.append(dict(source=source, kind="mcq", prompt=fmt_mcq(r["question"], texts), gold=gold))
    return out


def load_mmlu(n):
    ds = load_dataset("cais/mmlu", "all", split="test")
    out = []
    for r in sample(ds, n):
        out.append(dict(source="mmlu", kind="mcq",
                        prompt=fmt_mcq(r["question"], r["choices"]),
                        gold=LETTERS[r["answer"]]))
    return out


def load_gsm8k(n):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for r in sample(ds, n):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append(dict(source="gsm8k", kind="numeric",
                        prompt=r["question"].strip() + NUM_SUFFIX, gold=gold))
    return out


def main():
    n = config.N_PER_SOURCE
    rows = []
    rows += load_arc("ARC-Easy", "arc_easy", n["arc_easy"])
    rows += load_arc("ARC-Challenge", "arc_challenge", n["arc_challenge"])
    rows += load_mmlu(n["mmlu"])
    rows += load_gsm8k(n["gsm8k"])
    random.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"q{i:05d}"

    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(config.QUERIES_PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} queries to {config.QUERIES_PATH}")


if __name__ == "__main__":
    main()
