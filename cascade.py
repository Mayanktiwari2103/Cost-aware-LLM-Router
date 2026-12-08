#!/usr/bin/env python3
"""
cascade.py  --  Step B, part 1: the cascade mechanics, fixed policies, oracle.

WHAT A CASCADE IS HERE
----------------------
For one question:
  1. call an ENTRY tier
  2. look at the answer for a visible SYMPTOM of breakage
  3. if it looks unreadable -> try a cheap REPAIR at the same tier
  4. if it is still broken (or it ran out of tokens) -> ESCALATE to a bigger tier
  5. pay for every call made; keep the last answer

No answer key is used to make any of those decisions. Only the oracle below
is allowed to peek, and that is clearly labelled.

WHAT THIS PART MEASURES
-----------------------
The policies that need no learned router, so we can see the mechanics work
and get the ceiling before plugging the bandit in:

  always-small / medium / large                 (no cascade, your baselines)
  small -> escalate                             (the textbook FrugalGPT shape)
  small -> repair -> escalate
  medium -> escalate                            (your "don't start at small" idea)
  medium -> repair -> escalate
  ORACLE                                        (cheapest option that is correct)

All of these are deterministic -- no seeds needed, runs in about a second.

Part 2 adds the learned entry-tier policies (router alone, router+cascade,
cascade-aware router). Run `python cascade.py --inspect` to print what your
simulator.py and linucb.py expose so part 2 can call them correctly.

REWARD
------
Same definition as simulator.py:
    reward = quality - lambda * (cost / cost_scale)
with cost_scale = average LARGE cost on TRAIN rows of config.COST_REF_SOURCES,
so every number here is comparable with your existing results.

FILES
-----
Reads : data/queries.jsonl, data/log.jsonl, data/excluded_ids.json,
        data/reformat_log.jsonl, results/test_check_cache.json (optional)
Writes: results/cascade_part1.json
Run   : python cascade.py
"""

import argparse
import json
import os
from collections import defaultdict

from symptoms import read_jsonl, load_excluded, unparseable, ran_out

QUERIES_PATH = os.path.join("data", "queries.jsonl")
LOG_PATH     = os.path.join("data", "log.jsonl")
REPAIR_PATH  = os.path.join("data", "reformat_log.jsonl")
TESTS_PATH   = os.path.join("results", "test_check_cache.json")
OUT_PATH     = os.path.join("results", "cascade_part1.json")

TIERS   = ("small", "medium", "large")
NEXT_UP = {"small": "medium", "medium": "large", "large": None}
DEFAULT_LAMBDAS = [0.0, 0.1, 0.5, 1.0, 2.0]
DEFAULT_COST_REF = ["arc_easy", "mmlu", "gsm8k"]


# ----------------------------------------------------------------- loading

def load_test_cache():
    """
    Load test_check.py's cache if we can understand it.

    That file was written before this script, so we try the shapes it is
    likely to have and say what we found. Returns {(id, tier): passed_bool}.
    """
    if not os.path.exists(TESTS_PATH):
        print("  note: results/test_check_cache.json not found -- "
              "running without the code-test symptom")
        return {}
    try:
        with open(TESTS_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        print(f"  note: could not read test cache ({e})")
        return {}
    if not isinstance(raw, dict):
        print("  note: test cache is not a dict -- ignoring")
        return {}

    def truthy(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, dict):
            for k in ("passed", "ok", "pass", "success"):
                if k in v:
                    return bool(v[k])
        return None

    out = {}
    for key, val in raw.items():
        # shape A: "<id>|<tier>" or "<id>__<tier>" or "<id>::<tier>"
        for sep in ("|", "__", "::", "#"):
            if sep in str(key):
                qid, _, tier = str(key).partition(sep)
                if tier in TIERS:
                    t = truthy(val)
                    if t is not None:
                        out[(qid, tier)] = t
                break
        else:
            # shape B: {"<id>": {"small": ..., "medium": ...}}
            if isinstance(val, dict) and any(t in val for t in TIERS):
                for tier in TIERS:
                    if tier in val:
                        t = truthy(val[tier])
                        if t is not None:
                            out[(str(key), tier)] = t
    if out:
        print(f"  test-check cache: {len(out)} (id, tier) entries understood")
    else:
        print("  note: test cache shape not recognised -- "
              "running without the code-test symptom")
    return out


def load_everything():
    queries  = {q["id"]: q for q in read_jsonl(QUERIES_PATH)}
    log      = read_jsonl(LOG_PATH)
    excluded = load_excluded()

    seen = defaultdict(set)
    for r in log:
        if r.get("tier") in TIERS:
            seen[r["id"]].add(r["tier"])
    usable = {q for q, t in seen.items()
              if len(t) == 3 and q not in excluded and q in queries}

    tests = load_test_cache()

    # repairs[(id, tier)] = {quality, cost, latency, still_unreadable}
    repairs = {}
    if os.path.exists(REPAIR_PATH):
        for r in read_jsonl(REPAIR_PATH):
            q = queries.get(r["id"])
            if q is None:
                continue
            still_bad, _ = unparseable(r.get("repair_response"), q.get("kind"))
            repairs[(r["id"], r.get("tier", "small"))] = {
                "quality": float(r["repair_quality"]),
                "cost": float(r["repair_cost"]),
                "latency": float(r.get("repair_latency", 0.0)),
                "still_unreadable": still_bad,
            }
        print(f"  repairs available: {len(repairs)}")

    # records[id] = {"q": query, "tiers": {tier: {...}}}
    records = {}
    for r in log:
        tier, qid = r.get("tier"), r.get("id")
        if tier not in TIERS or qid not in usable:
            continue
        q = records.setdefault(qid, {"q": queries[qid], "tiers": {}})
        bad, _ = unparseable(r.get("response"), queries[qid].get("kind"))
        failed_tests = tests.get((qid, tier))
        q["tiers"][tier] = {
            "quality": float(r.get("quality", 0.0)),
            "cost": float(r.get("cost", 0.0)),
            "latency": float(r.get("latency", 0.0)),
            "unreadable": bad,
            "ran_out": ran_out(r),
            "failed_tests": (failed_tests is False),
        }
    return records, repairs


def cost_scale_from(records):
    """
    The same unit simulator.py uses: average LARGE cost over TRAIN rows of
    the reference sources. Keeps every reward here comparable with your
    existing results.
    """
    try:
        import config
        refs = list(getattr(config, "COST_REF_SOURCES", DEFAULT_COST_REF))
    except Exception:
        refs = DEFAULT_COST_REF
    vals = [rec["tiers"]["large"]["cost"] for rec in records.values()
            if rec["q"].get("split") == "train" and rec["q"].get("source") in refs]
    scale = sum(vals) / len(vals) if vals else 1.0
    print(f"  cost_scale = ${scale:.6f} "
          f"(avg large cost on train rows of {refs}, n={len(vals)})")
    return scale


# ----------------------------------------------------------------- the cascade

def symptom(rec, tier):
    """
    What, if anything, looks broken -- using ONLY things visible at run time.
    Order matters: an empty reply is a token blow-up, not a format slip.
    """
    cell = rec["tiers"][tier]
    if cell["ran_out"]:
        return "ran_out"
    if cell["failed_tests"]:
        return "failed_tests"
    if cell["unreadable"]:
        return "unreadable"
    return None


def run_cascade(rec, repairs, entry, use_repair=True, escalate_to="large"):
    """
    Play one question through the cascade and return what it cost and got.

    use_repair  : try the cheap same-tier repair when the answer is unreadable
    escalate_to : "large" (go straight to the top, like retry.py) or
                  "next"  (one tier up)
    """
    qid   = rec["q"]["id"]
    cell  = rec["tiers"][entry]
    cost  = cell["cost"]
    secs  = cell["latency"]
    qual  = cell["quality"]
    path  = [entry]

    sym = symptom(rec, entry)
    if sym is None:
        return qual, cost, secs, path, False, False

    repaired = False
    if sym == "unreadable" and use_repair and (qid, entry) in repairs:
        rep = repairs[(qid, entry)]
        cost += rep["cost"]
        secs += rep["latency"]
        qual  = rep["quality"]
        path.append(entry + "+repair")
        repaired = True
        # At run time we can only see whether it is READABLE now, not whether
        # it is right. Readable -> accept it. Still unreadable -> escalate.
        if not rep["still_unreadable"]:
            return qual, cost, secs, path, False, True

    target = "large" if escalate_to == "large" else NEXT_UP[entry]
    if target is None or target == entry:
        return qual, cost, secs, path, False, repaired

    big = rec["tiers"][target]
    cost += big["cost"]
    secs += big["latency"]
    qual  = big["quality"]
    path.append(target)
    return qual, cost, secs, path, True, repaired


# ----------------------------------------------------------------- policies

def policy_fixed(entry, cascade, use_repair, escalate_to="large"):
    """Build a policy that always starts at the same tier."""
    def run(rec, repairs):
        if not cascade:
            c = rec["tiers"][entry]
            return c["quality"], c["cost"], c["latency"], [entry], False, False
        return run_cascade(rec, repairs, entry, use_repair, escalate_to)
    return run


def policy_oracle(rec, repairs):
    """
    CHEATS -- uses the answer key. The cheapest option that is actually
    correct, among: small, small+repair, medium, medium+repair, large.
    This is the ceiling, not a policy you could ship.
    """
    qid = rec["q"]["id"]
    options = []
    for tier in TIERS:
        c = rec["tiers"][tier]
        options.append((c["quality"], c["cost"], c["latency"], [tier]))
        rep = repairs.get((qid, tier))
        if rep:
            options.append((rep["quality"], c["cost"] + rep["cost"],
                            c["latency"] + rep["latency"], [tier + "+repair"]))
    correct = [o for o in options if o[0] >= 1.0]
    best = min(correct, key=lambda o: o[1]) if correct else \
           min(options, key=lambda o: o[1])
    return best[0], best[1], best[2], best[3], False, False


# ----------------------------------------------------------------- scoring

def evaluate(records, ids, policy, repairs, lam, scale, always_large_cost):
    n = len(ids)
    if n == 0:
        return None
    tot_q = tot_c = tot_s = 0.0
    esc = rep = wasted = 0
    mix = defaultdict(int)

    for qid in ids:
        rec = records[qid]
        q, c, s, path, escalated, repaired = policy(rec, repairs)
        tot_q += q
        tot_c += c
        tot_s += s
        esc += int(escalated)
        rep += int(repaired)
        mix[path[0]] += 1
        # "wasted" = we paid for a second call although the first answer was
        # already correct. With 100%-precision symptoms this should be 0.
        if (escalated or repaired) and rec["tiers"][path[0]]["quality"] >= 1.0:
            wasted += 1

    acc  = tot_q / n
    cost = tot_c / n
    return {
        "accuracy": round(acc, 4),
        "cost_per_query": round(cost, 8),
        "cost_vs_always_large": round(cost / always_large_cost, 4)
                                if always_large_cost else None,
        "reward": round(acc - lam * (cost / scale), 4),
        "escalation_rate": round(esc / n, 4),
        "repair_rate": round(rep / n, 4),
        "wasted_second_calls": wasted,
        "seconds_per_query": round(tot_s / n, 3),
        "entry_mix": {k: round(v / n, 3) for k, v in sorted(mix.items())},
    }


# ----------------------------------------------------------------- inspect

def inspect_modules():
    """Print what simulator.py and linucb.py expose, so part 2 can use them."""
    import inspect as _i
    for name in ("simulator", "linucb", "baselines", "features"):
        print(f"\n===== {name}.py =====")
        try:
            mod = __import__(name)
        except Exception as e:
            print(f"  could not import: {e}")
            continue
        for attr in sorted(dir(mod)):
            if attr.startswith("_"):
                continue
            obj = getattr(mod, attr)
            try:
                if _i.isclass(obj) and obj.__module__ == name:
                    print(f"  class {attr}")
                    for m in sorted(dir(obj)):
                        if m.startswith("_") and m != "__init__":
                            continue
                        f = getattr(obj, m)
                        if callable(f):
                            try:
                                print(f"      .{m}{_i.signature(f)}")
                            except Exception:
                                print(f"      .{m}(?)")
                elif _i.isfunction(obj) and obj.__module__ == name:
                    print(f"  def {attr}{_i.signature(obj)}")
            except Exception:
                pass


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true",
                    help="print simulator/linucb APIs and exit")
    ap.add_argument("--lambdas", default=None,
                    help="comma list, e.g. 0,0.1,0.5,1,2")
    ap.add_argument("--escalate-to", default="large", choices=["large", "next"])
    args = ap.parse_args()

    if args.inspect:
        inspect_modules()
        return

    lambdas = ([float(x) for x in args.lambdas.split(",")]
               if args.lambdas else DEFAULT_LAMBDAS)

    print("\nLoading...")
    records, repairs = load_everything()
    scale = cost_scale_from(records)
    print(f"  usable queries: {len(records)}")

    by_split = defaultdict(list)
    for qid, rec in records.items():
        by_split[rec["q"].get("split", "?")].append(qid)

    policies = {
        "always-small":            policy_fixed("small",  False, False),
        "always-medium":           policy_fixed("medium", False, False),
        "always-large":            policy_fixed("large",  False, False),
        "small->escalate":         policy_fixed("small",  True,  False, args.escalate_to),
        "small->repair->escalate": policy_fixed("small",  True,  True,  args.escalate_to),
        "medium->escalate":        policy_fixed("medium", True,  False, args.escalate_to),
        "medium->repair->escalate":policy_fixed("medium", True,  True,  args.escalate_to),
        "ORACLE (cheats)":         policy_oracle,
    }

    results = {}
    for split in ("id_test", "ood", "train"):
        ids = by_split.get(split)
        if not ids:
            continue
        al = sum(records[i]["tiers"]["large"]["cost"] for i in ids) / len(ids)

        for lam in lambdas:
            print(f"\n{'=' * 78}")
            print(f"{split}   n={len(ids)}   lambda={lam}")
            print(f"{'policy':<26}{'acc':>7}{'cost%':>8}{'reward':>9}"
                  f"{'esc%':>7}{'rep%':>7}{'wasted':>8}{'sec':>7}")
            for name, pol in policies.items():
                m = evaluate(records, ids, pol, repairs, lam, scale, al)
                results[f"{split}|{lam}|{name}"] = m
                print(f"{name:<26}{m['accuracy']:>7.3f}"
                      f"{100*m['cost_vs_always_large']:>7.0f}%"
                      f"{m['reward']:>9.3f}"
                      f"{100*m['escalation_rate']:>6.0f}%"
                      f"{100*m['repair_rate']:>6.0f}%"
                      f"{m['wasted_second_calls']:>8}"
                      f"{m['seconds_per_query']:>7.2f}")

    # Per-source view at the middle lambda, to show where the entry tier matters.
    mid = 0.5 if 0.5 in lambdas else lambdas[len(lambdas) // 2]
    by_source = defaultdict(list)
    for qid, rec in records.items():
        if rec["q"].get("split") in ("id_test", "ood"):
            by_source[rec["q"].get("source")].append(qid)

    print(f"\n{'=' * 78}")
    print(f"PER SOURCE (id_test + ood), lambda={mid}  -- reward")
    names  = ["always-small", "always-medium", "small->repair->escalate",
              "medium->escalate", "ORACLE (cheats)"]
    labels = ["small", "medium", "small+rep", "medium+esc", "oracle"]
    print(f"{'source':<16}" + "".join(f"{l:>11}" for l in labels))
    for src in sorted(by_source):
        ids = by_source[src]
        al = sum(records[i]["tiers"]["large"]["cost"] for i in ids) / len(ids)
        row = f"{src:<16}"
        for n in names:
            m = evaluate(records, ids, policies[n], repairs, mid, scale, al)
            results[f"source:{src}|{mid}|{n}"] = m
            row += f"{m['reward']:>11.3f}"
        print(row)
    print("  small      = always-small, no cascade")
    print("  medium     = always-medium, no cascade")
    print("  small+rep  = start small, repair, then escalate")
    print("  medium+esc = start medium, escalate  (your idea)")
    print("  oracle     = cheapest correct option (cheats)")

    os.makedirs("results", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"cost_scale": scale, "lambdas": lambdas,
                   "escalate_to": args.escalate_to, "results": results}, f, indent=2)
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()