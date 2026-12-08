"""Step 3: run every query through every tier and record the outcome table.

Output: data/log.jsonl, one line per (query, tier):
  {id, tier, model, quality, cost, latency, prompt_tokens, completion_tokens,
   finish_reason, response, ts}

Free-plan friendly:
  * one worker per tier (the tiers run side by side), each pacing itself
  * long timeouts and retries for slow connections
  * a tier STOPS for the day when Groq says its daily limit is used up
  * resumable: re-running skips (id, tier) pairs already in the log
  * sources are interleaved (round-robin), so a partial run stays balanced
  * counts how often Groq made us wait (per-minute rate limit) -- many waits
    means MIN_SECONDS_BETWEEN_CALLS in config.py should go up

Usage:
  python generate_log.py --limit 30                    # first 30 queries (after interleaving)
  python generate_log.py --per-source 15               # first 15 queries of EVERY source (skips ones already done)
  python generate_log.py                               # full run (re-run daily until complete)
  python generate_log.py --tiers small                 # only one tier
  python generate_log.py --per-source 15 --tiers allam # test a candidate tier from config.CANDIDATE_TIERS
"""
import argparse
import json
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

import config
from scoring import score

_write_lock = threading.Lock()
_clients = {}
_waits = defaultdict(lambda: [0, 0.0])  # tier -> [number of rate-limit waits, seconds waited]


class DailyLimit(Exception):
    pass


def client_for(tier):
    if tier not in _clients:
        t = config.ALL_TIERS[tier]
        key = os.environ.get(t["key_env"])
        if not key:
            raise SystemExit(f"{t['key_env']} is not set in this terminal.")
        _clients[tier] = OpenAI(base_url=t["base_url"], api_key=key,
                                timeout=config.REQUEST_TIMEOUT_SECONDS, max_retries=0)
    return _clients[tier]


def call_model(tier, prompt, max_tokens, attempts=6):
    t = config.ALL_TIERS[tier]
    for attempt in range(attempts):
        try:
            start = time.time()
            resp = client_for(tier).chat.completions.create(
                model=t["model"], messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=config.TEMPERATURE)
            latency = time.time() - start
            choice = resp.choices[0]
            pt = resp.usage.prompt_tokens if resp.usage else 0
            ct = resp.usage.completion_tokens if resp.usage else 0
            return choice.message.content or "", pt, ct, latency, choice.finish_reason
        except RateLimitError as e:
            if "per day" in str(e).lower():
                raise DailyLimit(str(e))
            retry_after = None
            try:
                retry_after = float(e.response.headers.get("retry-after"))
            except Exception:
                pass
            wait = min(retry_after or 30, 120) + 1
            _waits[tier][0] += 1
            _waits[tier][1] += wait
            time.sleep(wait)
        except APIConnectionError:  # includes timeouts
            time.sleep(5 * (attempt + 1))
        except APIStatusError as e:
            if e.status_code >= 500:
                time.sleep(5 * (attempt + 1))
            else:
                raise
    raise RuntimeError("gave up after repeated errors")


def max_tokens_for(tier, q):
    kind_cap = config.MAX_OUTPUT_TOKENS_BY_KIND.get(q["kind"], config.MAX_OUTPUT_TOKENS)
    tier_cap = config.ALL_TIERS[tier].get("max_tokens")
    return min(kind_cap, tier_cap) if tier_cap else kind_cap


def run_tier(tier, todo, out_f):
    t = config.ALL_TIERS[tier]
    done, last = 0, 0.0
    for q in todo:
        gap = config.MIN_SECONDS_BETWEEN_CALLS - (time.time() - last)
        if gap > 0:
            time.sleep(gap)
        last = time.time()
        try:
            text, pt, ct, latency, finish = call_model(tier, q["prompt"], max_tokens_for(tier, q))
        except DailyLimit:
            print(f"[{tier}] daily limit reached after {done} calls this run. Re-run later to resume.")
            return
        except Exception as e:
            print(f"[{tier}] failed on {q['id']}: {e}")
            continue
        cost = (pt * t["price_in"] + ct * t["price_out"]) / 1e6
        row = dict(id=q["id"], tier=tier, model=t["model"], quality=score(q["kind"], text, q["gold"]),
                   cost=cost, latency=latency, prompt_tokens=pt, completion_tokens=ct,
                   finish_reason=finish, response=text,
                   ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        with _write_lock:
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
        done += 1
        if done % 25 == 0:
            print(f"[{tier}] {done}/{len(todo)} done this run (rate-limit waits so far: {_waits[tier][0]})")
    print(f"[{tier}] finished: {done} calls this run")


def interleave(queries):
    """Round-robin over sources, keeping each source's file order: a, b, c, a, b, c, ..."""
    by_source = defaultdict(list)
    for q in queries:
        by_source[q["source"]].append(q)
    lists = list(by_source.values())
    out = []
    for i in range(max(map(len, lists), default=0)):
        out.extend(lst[i] for lst in lists if i < len(lst))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries (after interleaving)")
    ap.add_argument("--per-source", type=int, default=None, help="only the first N queries of each source")
    ap.add_argument("--tiers", default=None, help="comma-separated, e.g. small,medium or allam")
    args = ap.parse_args()

    queries = [json.loads(l) for l in open(config.QUERIES_PATH, encoding="utf-8")]
    if args.per_source:
        seen, picked = {}, []
        for q in queries:
            if seen.get(q["source"], 0) < args.per_source:
                picked.append(q)
                seen[q["source"]] = seen.get(q["source"], 0) + 1
        queries = picked
    queries = interleave(queries)
    if args.limit:
        queries = queries[: args.limit]
    tiers = args.tiers.split(",") if args.tiers else list(config.TIERS)
    unknown = [t for t in tiers if t not in config.ALL_TIERS]
    if unknown:
        raise SystemExit(f"unknown tier(s) {unknown}; choose from {list(config.ALL_TIERS)}")

    done = set()
    if os.path.exists(config.LOG_PATH):
        for l in open(config.LOG_PATH, encoding="utf-8"):
            r = json.loads(l)
            done.add((r["id"], r["tier"]))

    plan = {tier: [q for q in queries if (q["id"], tier) not in done] for tier in tiers}
    for tier, todo in plan.items():
        print(f"[{tier}] {config.ALL_TIERS[tier]['model']}: {len(todo)} calls to make "
              f"({len(queries) - len(todo)} already done)")

    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(config.LOG_PATH, "a", encoding="utf-8") as out_f, ThreadPoolExecutor(len(tiers)) as ex:
        for f in [ex.submit(run_tier, tier, todo, out_f) for tier, todo in plan.items()]:
            f.result()
    print("\nrate-limit waits (per-minute limit) this run:")
    for tier in tiers:
        n, secs = _waits[tier]
        print(f"  {tier:8s} {n:4d} waits, {secs:6.0f} s waited")
    print("  (a few is fine; many means raise MIN_SECONDS_BETWEEN_CALLS in config.py)")
    print("done")


if __name__ == "__main__":
    main()
