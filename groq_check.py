"""Step 3a: see which models your Groq key can use, and what limits a model has.

Setup (PowerShell, same window you run this in):
    pip install openai
    $env:GROQ_API_KEY="paste-your-key-here"

Usage:
    python groq_check.py                   # list the models your key can use
    python groq_check.py MODEL_ID          # send one tiny request to that model and
                                           # print latency, token usage and rate-limit headers
    python groq_check.py MODEL_ID SOURCE   # same, but with a REAL query from data/queries.jsonl
                                           # (SOURCE = arc_easy, gsm8k, mmlu, mbpp, triviaqa, ...)
                                           # and it grades the reply, so you see tokens per call

The key is read from the environment and is never printed.
"""
import json
import os
import sys
import time

from openai import OpenAI

BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
key = os.environ.get("GROQ_API_KEY")
if not key:
    raise SystemExit('GROQ_API_KEY is not set. In PowerShell run:  $env:GROQ_API_KEY="paste-your-key-here"')

client = OpenAI(base_url=BASE_URL, api_key=key)


def list_models():
    models = [m.model_dump() for m in client.models.list().data]
    models.sort(key=lambda m: (m.get("owned_by") or "", m["id"]))
    print(f"{len(models)} models available to your key:\n")
    print(f"{'model id':45s} {'owner':18s} {'context':>8s}  active")
    for m in models:
        print(f"{m['id']:45s} {str(m.get('owned_by')):18s} {str(m.get('context_window', '?')):>8s}  {m.get('active', '?')}")
    print("\nIgnore speech/audio and safety-guard models (whisper, tts, guard, etc.); we need chat models.")


def pick_query(source):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "queries.jsonl")
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"] == source:
                return r
    raise SystemExit(f"no query with source {source!r} in {path}")


def test_model(model_id, source=None):
    q = pick_query(source) if source else None
    prompt = q["prompt"] if q else "Reply with one short sentence: what is 2+2?"
    start = time.time()
    raw = client.chat.completions.with_raw_response.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2048 if q else 300,  # leave room: reasoning models "think" before answering
        temperature=0,
    )
    latency = time.time() - start
    resp = raw.parse()
    choice = resp.choices[0]
    text = choice.message.content or ""
    print(f"model:         {model_id}" + (f"   (query: {q['id']}, {q['source']})" if q else ""))
    print(f"finish_reason: {choice.finish_reason}" + ("   <-- hit the token limit!" if choice.finish_reason == "length" else ""))
    print(f"reply (end):   ...{text[-200:]!r}" if len(text) > 200 else f"reply:         {text!r}")
    print(f"latency:       {latency:.2f}s")
    if resp.usage:
        details = getattr(resp.usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", None) if details else None
        extra = f" (of which reasoning={reasoning})" if reasoning is not None else ""
        print(f"tokens:        prompt={resp.usage.prompt_tokens} completion={resp.usage.completion_tokens}{extra}"
              f" total={resp.usage.prompt_tokens + resp.usage.completion_tokens}")
    if q:
        import scoring
        ok = scoring.score(q["kind"], text, q["gold"])
        print(f"graded:        {'CORRECT' if ok == 1.0 else 'WRONG'}")
    limits = {k: v for k, v in raw.headers.items() if k.lower().startswith(("x-ratelimit", "retry-after"))}
    print("rate-limit headers:", dict(sorted(limits.items())) if limits else "(none returned; read the Limits page instead)")
    print("-" * 60)


if __name__ == "__main__":
    list_models() if len(sys.argv) < 2 else test_model(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)