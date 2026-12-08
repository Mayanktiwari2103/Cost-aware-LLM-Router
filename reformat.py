#!/usr/bin/env python3
"""
reformat.py  --  the "repair before escalate" experiment.

THE IDEA
--------
symptoms.py found 141 small-tier answers that cannot be read at all:
103 with no "Answer:" line, 35 with no A-E letter after the marker,
3 with no code block. Your scorer marks every one of them wrong.

But a missing "Answer:" line is not the same as a wrong answer. The model
may have known perfectly well and simply written it badly.

This script finds out. For each unreadable answer it shows the model what
it already wrote and asks it to state just the final answer in the right
format. Then it grades the repaired answer with your own scoring.py.

The number we want: of those 141, how many were right underneath?

WHY IT MATTERS
--------------
Repairing costs a second SMALL call. Escalating costs a LARGE call.
  repair     : 0.10 + 0.10 = 0.20   (in your cost_norm units)
  escalate   : 0.10 + 1.00 = 1.10
If repair works, the cascade gets a step that is ~5x cheaper than
escalation. If it does not work, we have shown that small genuinely did
not know, which justifies escalating -- also a result worth reporting.

WHAT IT TOUCHES
---------------
Reads  : data/queries.jsonl, data/log.jsonl   (never modified)
Writes : data/reformat_log.jsonl              (new file, resumable)
         results/reformat_results.json
Calls  : the SMALL tier only, once per broken answer (141 calls).

FLAGS
-----
  --dry-run       show the prompts, make no calls
  --limit N       only do the first N (use --limit 5 as a smoke test first)
  --tier NAME     which tier's broken answers to repair (default: small)

RUN
---
  $env:GROQ_API_KEY="..."        (PowerShell, every new window)
  python reformat.py --dry-run --limit 3
  python reformat.py --limit 5
  python reformat.py
"""

import argparse
import inspect
import json
import os
import sys
import time

# We reuse the EXACT same "is this readable?" test as symptoms.py, so the
# rows repaired here are precisely the rows counted there.
from symptoms import read_jsonl, load_excluded, unparseable

QUERIES_PATH = os.path.join("data", "queries.jsonl")
LOG_PATH     = os.path.join("data", "log.jsonl")
OUT_JSONL    = os.path.join("data", "reformat_log.jsonl")
OUT_JSON     = os.path.join("results", "reformat_results.json")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


# ------------------------------------------------------- reading your config

def load_config():
    """
    Pull the model id, prices and pacing out of your config.py.

    Your config.py was written before this script, so instead of assuming
    names we look for the usual ones and report what we found. If the model
    id cannot be found you can pass it with --model.
    """
    info = {"model": None, "price_in": None, "price_out": None,
            "pause": 6.0, "timeout": 90.0, "max_tokens": 512}
    try:
        import config
    except Exception as e:
        print(f"  note: could not import config.py ({e}); using defaults")
        return info

    for name in ("MIN_SECONDS_BETWEEN_CALLS",):
        if hasattr(config, name):
            info["pause"] = float(getattr(config, name))
    for name in ("REQUEST_TIMEOUT_SECONDS",):
        if hasattr(config, name):
            info["timeout"] = float(getattr(config, name))

    # Find a mapping of tier name -> settings, whatever it is called.
    for name in ("TIERS", "MODELS", "TIER_MODELS", "TIER_CONFIG"):
        tiers = getattr(config, name, None)
        if isinstance(tiers, dict):
            info["_tiers"] = tiers
            break
    return info


def tier_settings(cfg, tier):
    """Get the model id and prices for one tier out of whatever config holds."""
    tiers = cfg.get("_tiers")
    if not isinstance(tiers, dict) or tier not in tiers:
        return None, None, None
    entry = tiers[tier]
    if isinstance(entry, str):
        return entry, None, None
    if isinstance(entry, dict):
        model = None
        for k in ("model", "model_id", "id", "name"):
            if k in entry:
                model = entry[k]
                break
        pin = pout = None
        for k in ("price_in", "price_input", "input_price", "in"):
            if k in entry:
                pin = float(entry[k])
                break
        for k in ("price_out", "price_output", "output_price", "out"):
            if k in entry:
                pout = float(entry[k])
                break
        return model, pin, pout
    return None, None, None


# ------------------------------------------------------- grading with YOURS

def make_grader():
    """
    Build a function that grades an answer using YOUR scoring.py.

    We do not guess the argument order. We read the real signature of
    scoring.score and fill in each parameter by its NAME, so this works
    whether your function is score(kind, response, gold) or
    score(query, response) or anything similar.
    """
    import scoring
    fn = getattr(scoring, "score", None)
    if fn is None:
        raise SystemExit("scoring.py has no function called score().")
    params = list(inspect.signature(fn).parameters)

    def grade(query, response):
        pool = {
            "kind": query.get("kind"), "question_kind": query.get("kind"),
            "qkind": query.get("kind"), "task": query.get("kind"),
            "response": response, "answer": response, "text": response,
            "completion": response, "output": response, "reply": response,
            "gold": query.get("gold"), "gold_answer": query.get("gold"),
            "target": query.get("gold"), "reference": query.get("gold"),
            "query": query, "question": query, "item": query, "row": query,
            "record": query, "q": query,
            "prompt": query.get("prompt"),
        }
        kwargs = {p: pool[p] for p in params if p in pool}
        missing = [p for p in params
                   if p not in kwargs
                   and inspect.signature(fn).parameters[p].default is inspect._empty]
        if missing:
            raise SystemExit(
                f"Cannot call scoring.score: it needs {missing}, which this "
                f"script does not recognise.\nIts parameters are: {params}\n"
                f"Paste that line to me and I will fix this function."
            )
        return float(fn(**kwargs))

    print(f"  grading with scoring.score({', '.join(params)})")
    return grade


# ------------------------------------------------------- the repair prompt

def repair_prompt(query, previous, max_prev_chars=1200):
    """
    Build the short 'say it properly this time' request.

    We include the question and the model's OWN previous answer, then ask
    for just the final line. The model keeps the thinking it already did;
    it only has to write it down correctly. The previous answer is trimmed
    because allam-2-7b has a small (~4k) context window.
    """
    kind = query.get("kind")
    prev = (previous or "").strip()
    if len(prev) > max_prev_chars:
        prev = prev[:max_prev_chars] + " ...[trimmed]"

    if kind == "mcq":
        want = "Answer: <a single letter A, B, C, D or E>"
    elif kind == "numeric":
        want = "Answer: <just the number, no units, no words>"
    elif kind == "code":
        want = ("the complete function in ONE ```python code block, "
                "and nothing else")
    else:  # qa
        want = "Answer: <the short answer only, a few words at most>"

    return (
        f"{query.get('prompt','')}\n\n"
        f"Your previous response was:\n\"\"\"\n{prev}\n\"\"\"\n\n"
        f"That response was not in the required format. "
        f"Do not solve it again and do not explain. "
        f"Reply with only {want}"
    )


# ------------------------------------------------------- the call

def make_caller(model, timeout):
    """A plain Groq chat call through the OpenAI SDK, which you already have."""
    try:
        from openai import OpenAI
    except Exception:
        raise SystemExit("The 'openai' package is missing. "
                         "Run: python -m pip install openai")
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY is not set in this terminal.\n"
                         'PowerShell:  $env:GROQ_API_KEY="your-key"')
    client = OpenAI(api_key=key, base_url=GROQ_BASE_URL, timeout=timeout)

    def call(prompt, max_tokens):
        t0 = time.time()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=max_tokens,
        )
        choice = resp.choices[0]
        return {
            "response": choice.message.content or "",
            "finish_reason": choice.finish_reason,
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "latency": round(time.time() - t0, 3),
        }
    return call


# ------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="small")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=None,
                    help="override the model id if config.py cannot be read")
    args = ap.parse_args()

    cfg = load_config()
    model, pin, pout = tier_settings(cfg, args.tier)
    model = args.model or model
    if not model:
        raise SystemExit(
            f"Could not find the model id for tier '{args.tier}' in config.py.\n"
            f"Pass it directly, e.g.  python reformat.py --model allam-2-7b"
        )
    if pin is None or pout is None:
        pin, pout = 0.05, 0.08   # the stand-in prices from your CLAUDE.md
        print("  note: prices not found in config.py; using the $0.05/$0.08 stand-in")

    queries  = {q["id"]: q for q in read_jsonl(QUERIES_PATH)}
    log      = read_jsonl(LOG_PATH)
    excluded = load_excluded()

    # The same usable-query rule every other script uses.
    from collections import defaultdict
    seen = defaultdict(set)
    for r in log:
        if r.get("tier") in ("small", "medium", "large"):
            seen[r["id"]].add(r["tier"])
    usable = {q for q, t in seen.items()
              if len(t) == 3 and q not in excluded and q in queries}

    # Pick out the unreadable answers of this tier.
    targets = []
    for r in log:
        if r.get("tier") != args.tier or r.get("id") not in usable:
            continue
        q = queries[r["id"]]
        bad, reason = unparseable(r.get("response"), q.get("kind"))
        if bad:
            targets.append((q, r, reason))

    # Resume: skip anything already done.
    done = set()
    if os.path.exists(OUT_JSONL):
        done = {row["id"] for row in read_jsonl(OUT_JSONL)}
    todo = [t for t in targets if t[0]["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]

    print(f"\nTier '{args.tier}' using model: {model}")
    print(f"Unreadable answers found : {len(targets)}")
    print(f"Already repaired         : {len(done)}")
    print(f"To do now                : {len(todo)}\n")

    if args.dry_run:
        for q, r, reason in todo[:3]:
            print("=" * 70)
            print(f"{q['id']}  ({q['source']}, {q['kind']})  reason: {reason}")
            print("-" * 70)
            print(repair_prompt(q, r.get("response")))
        print("\n(dry run -- no calls made)")
        return

    if not todo:
        print("Nothing to do.")
        return

    grade = make_grader()
    call  = make_caller(model, cfg["timeout"])
    pause = cfg["pause"]

    os.makedirs("results", exist_ok=True)
    out = open(OUT_JSONL, "a", encoding="utf-8")
    recovered = 0

    for i, (q, r, reason) in enumerate(todo, 1):
        prompt = repair_prompt(q, r.get("response"))
        max_tok = 1024 if q.get("kind") == "code" else 256
        try:
            res = call(prompt, max_tok)
        except Exception as e:
            print(f"  [{i}/{len(todo)}] {q['id']}  CALL FAILED: {e}")
            time.sleep(pause)
            continue

        try:
            quality = grade(q, res["response"])
        except SystemExit:
            raise
        except Exception as e:
            print(f"  [{i}/{len(todo)}] {q['id']}  GRADING FAILED: {e}")
            quality = 0.0

        cost = (res["prompt_tokens"] * pin
                + res["completion_tokens"] * pout) / 1e6

        row = {
            "id": q["id"], "source": q["source"], "kind": q["kind"],
            "tier": args.tier, "reason": reason,
            "original_response": r.get("response"),
            "original_quality": float(r.get("quality", 0.0)),
            "repair_response": res["response"],
            "repair_quality": quality,
            "repair_cost": cost,
            "repair_latency": res["latency"],
            "repair_prompt_tokens": res["prompt_tokens"],
            "repair_completion_tokens": res["completion_tokens"],
            "finish_reason": res["finish_reason"],
        }
        out.write(json.dumps(row) + "\n")
        out.flush()

        recovered += int(quality >= 1.0)
        mark = "OK " if quality >= 1.0 else "no "
        print(f"  [{i}/{len(todo)}] {mark} {q['id']:<16}{q['source']:<14}"
              f"{reason}")
        time.sleep(pause)

    out.close()
    print(f"\nRepaired now: {recovered}/{len(todo)}")
    print("Re-run this script to finish any that failed.")

    summarise()


def summarise():
    """Read everything repaired so far and print the per-source table."""
    if not os.path.exists(OUT_JSONL):
        return
    rows = read_jsonl(OUT_JSONL)
    if not rows:
        return
    from collections import defaultdict
    per = defaultdict(lambda: {"n": 0, "ok": 0, "cost": 0.0})
    tot = {"n": 0, "ok": 0, "cost": 0.0}
    for r in rows:
        ok = int(r["repair_quality"] >= 1.0)
        for b in (per[r["source"]], tot):
            b["n"] += 1
            b["ok"] += ok
            b["cost"] += r["repair_cost"]

    print("\nREPAIR RESULTS (all rows repaired so far)")
    print(f"{'source':<16}{'repaired':>10}{'rate':>9}")
    for s in sorted(per):
        b = per[s]
        print(f"{s:<16}{b['ok']:>4}/{b['n']:<5}{100.0*b['ok']/b['n']:>8.1f}%")
    print(f"{'TOTAL':<16}{tot['ok']:>4}/{tot['n']:<5}"
          f"{100.0*tot['ok']/tot['n']:>8.1f}%")
    print(f"\nTotal repair cost: ${tot['cost']:.6f} "
          f"for {tot['n']} calls")
    if tot["ok"]:
        print(f"Cost per answer recovered: ${tot['cost']/tot['ok']:.6f}")

    os.makedirs("results", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"total": tot, "per_source": {k: dict(v) for k, v in per.items()}},
                  f, indent=2)
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()