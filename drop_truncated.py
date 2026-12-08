"""Remove cut-off answers (finish_reason == "length") from data/log.jsonl so that
generate_log.py redoes them with the current token cap.

A timestamped backup of the log is written first (data/log.backup-YYYYmmdd-HHMMSS.jsonl).

Usage:
  python drop_truncated.py                  # drop cut-off rows of every tier
  python drop_truncated.py --tiers small    # only for some tiers
  python drop_truncated.py --dry-run        # just list them, change nothing
"""
import argparse
import json
import os
import shutil
from datetime import datetime

import config

ap = argparse.ArgumentParser()
ap.add_argument("--tiers", default=None, help="comma-separated, e.g. small,medium")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
tiers = set(args.tiers.split(",")) if args.tiers else None

if not os.path.exists(config.LOG_PATH):
    raise SystemExit(f"no log at {config.LOG_PATH}")
with open(config.LOG_PATH, encoding="utf-8") as f:
    lines = [l for l in f if l.strip()]

keep, dropped = [], []
for l in lines:
    r = json.loads(l)
    if r.get("finish_reason") == "length" and (tiers is None or r["tier"] in tiers):
        dropped.append((r["tier"], r["id"]))
    else:
        keep.append(l if l.endswith("\n") else l + "\n")

print(f"{len(lines)} rows in the log; {len(dropped)} cut-off rows to drop:")
for tier, qid in dropped:
    print(f"  {tier:8s} {qid}")
if not dropped or args.dry_run:
    raise SystemExit("nothing changed" + (" (dry run)" if args.dry_run else ""))

backup = os.path.join(config.DATA_DIR, f"log.backup-{datetime.now():%Y%m%d-%H%M%S}.jsonl")
shutil.copyfile(config.LOG_PATH, backup)
with open(config.LOG_PATH, "w", encoding="utf-8") as f:
    f.writelines(keep)
print(f"backup written to {backup}")
print(f"log now has {len(keep)} rows. Re-run generate_log.py with the same options to redo the dropped calls.")
