"""Relabel the rows of data/log.jsonl so each row's `tier` matches the CURRENT
config.py (TIERS + CANDIDATE_TIERS), using the MODEL that produced the row.

Why: on 2026-11-24 the tiers moved down one step:
    allam-2-7b          allam  -> small
    openai/gpt-oss-20b  small  -> medium
    openai/gpt-oss-120b medium -> large
    qwen/qwen3.8-27b    large  -> qwen   (kept, not deleted)

Rows written before the `model` field existed get their model from the OLD tier
names below. The script is safe to re-run (it maps by model, so a second run
changes nothing) and writes a timestamped backup first. Costs are not touched:
each row's cost was computed with its own model's price.

Usage:
  python remap_tiers.py --dry-run   # show what would change
  python remap_tiers.py             # do it
"""
import argparse
import json
import os
import shutil
from collections import Counter
from datetime import datetime

import config

# Tier -> model as it was BEFORE 2026-11-24 (only used for rows with no `model` field).
OLD_TIER_MODEL = {
    "small": "openai/gpt-oss-20b",
    "medium": "openai/gpt-oss-120b",
    "large": "qwen/qwen3.8-27b",
    "allam": "allam-2-7b",
}

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

model_to_tier = {}
for tier, t in config.ALL_TIERS.items():
    if t["model"] in model_to_tier:
        raise SystemExit(f"model {t['model']} is listed under two tiers in config.py")
    model_to_tier[t["model"]] = tier

with open(config.LOG_PATH, encoding="utf-8") as f:
    rows = [json.loads(l) for l in f if l.strip()]

changes, unknown = Counter(), []
for r in rows:
    model = r.get("model") or OLD_TIER_MODEL.get(r["tier"])
    if model not in model_to_tier:
        unknown.append((r["id"], r["tier"], model))
        continue
    new = model_to_tier[model]
    changes[(r["tier"], new, model)] += 1
    r["model"], r["tier"] = model, new

if unknown:
    raise SystemExit(f"{len(unknown)} rows have a model that is not in config.py, e.g. {unknown[:3]}. Nothing changed.")
pairs = Counter((r["id"], r["tier"]) for r in rows)
dups = [p for p, n in pairs.items() if n > 1]
if dups:
    raise SystemExit(f"relabelling would create duplicate (id, tier) rows, e.g. {dups[:3]}. Nothing changed.")

print(f"{len(rows)} rows:")
for (old, new, model), n in sorted(changes.items()):
    print(f"  {old:7s} -> {new:7s} {n:4d} rows  ({model})" + ("" if old != new else "   unchanged"))
if all(old == new for old, new, _ in changes) and all("model" in r for r in rows):
    raise SystemExit("already up to date; nothing changed")
if args.dry_run:
    raise SystemExit("dry run: nothing changed")

backup = os.path.join(config.DATA_DIR, f"log.backup-{datetime.now():%Y%m%d-%H%M%S}.jsonl")
shutil.copyfile(config.LOG_PATH, backup)
with open(config.LOG_PATH, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"backup written to {backup}")
print("log relabelled. Check with:  python Summarize_log.py")
