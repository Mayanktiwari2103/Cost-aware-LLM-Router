"""Central config. Edit the TIERS block before running generate_log.py.

Any OpenAI-compatible endpoint works (Ollama, Groq, OpenRouter, Together, vLLM...).
Prices are USD per 1M tokens -- look up the CURRENT price for your provider.
For local models (Ollama) there is no real price, so use made-up prices that
keep the same ratios as comparable hosted models; the router only cares that
bigger = costlier.
"""
import os

SEED = 42

# ---- Dataset design -------------------------------------------------------
# The agent trains on TRAIN_SOURCES (70% of each) and is tested on the held-out
# 30% (in-distribution). OOD_SOURCES are never used for training.
TRAIN_SOURCES = ["arc_easy", "mmlu", "gsm8k", "humaneval", "nq_open"]  # last two added 2026-11-27
                                                                        # by add_train_sources.py
OOD_SOURCES = ["arc_challenge", "mbpp", "general_qa"]  # general_qa -> GENERAL_QA below
TRAIN_FRAC = 0.7
# Reward unit: cost_norm = cost / (avg large-tier cost on the TRAIN rows of these sources).
# Kept FIXED to the original three sources so a reward means the same thing in every
# experiment (adding long HumanEval answers to train would otherwise shift the unit).
COST_REF_SOURCES = ["arc_easy", "mmlu", "gsm8k"]
GENERAL_QA = "triviaqa"  # or "nq_open"

# How many queries to sample from each source (start small to validate the pipeline).
N_PER_SOURCE = {
    "arc_easy": 200,       # easy, multiple choice           (train/ID)
    "mmlu": 300,           # mixed knowledge, multiple choice (train/ID)
    "gsm8k": 300,          # multi-step math, numeric answer  (train/ID)
    "arc_challenge": 200,  # harder science, multiple choice  (OOD)
    "mbpp": 150,           # Python code, scored by unit tests (OOD)
    "general_qa": 150,     # open-domain short-answer QA      (OOD)
    "humaneval": 100,      # Python code (HumanEval tests)    (train/ID, added Step 10)
    "nq_open": 150,        # open questions (Natural Qs)      (train/ID, added Step 10)
}

# Order matters: cheapest first. All three tiers come from Groq's free plan.
# Prices are USD per 1M tokens, from third-party pages dated Oct 2026 -- confirm on
# Groq's pricing page. Even though the free plan costs you nothing, we use the list
# prices so the cost column reflects real tradeoffs.
GROQ_URL = "https://api.groq.com/openai/v1"
# Tiers changed on 2026-11-24 (log rows relabelled by remap_tiers.py): with gpt-oss-20b
# as "small" it already solved ~88% of queries, so a router had almost nothing to learn.
# small = allam-2-7b: a 7B NON-reasoning model (0.58 on the 90-query test, ~220 tokens/call).
#   Groq publishes NO price for it; the prices are a STAND-IN copied from a comparable 8B
#   model -- replace if Groq lists one. Context window reportedly 4,096 tokens, hence the
#   lower max_tokens. Its limits (from headers): 7,000 requests/day, 6,000 tokens/min.
TIERS = {
    "small": dict(model="allam-2-7b", base_url=GROQ_URL, key_env="GROQ_API_KEY",
                  price_in=0.05, price_out=0.08, max_tokens=1024),
    "medium": dict(model="openai/gpt-oss-20b", base_url=GROQ_URL, key_env="GROQ_API_KEY",
                   price_in=0.075, price_out=0.30),
    "large": dict(model="openai/gpt-oss-120b", base_url=GROQ_URL, key_env="GROQ_API_KEY",
                  price_in=0.15, price_out=0.60),
}

# Candidate / archived tiers: logged under their own name so they never mix with TIERS rows.
# Run one with  python generate_log.py --per-source 15 --tiers qwen
# qwen was the old "large" tier: 10x the price of gpt-oss-120b but not more accurate.
# Its 90 smoke-test rows are kept in the log under the name "qwen".
CANDIDATE_TIERS = {
    "qwen": dict(model="qwen/qwen3.8-27b", base_url=GROQ_URL, key_env="GROQ_API_KEY",
                 price_in=0.80, price_out=4.00),  # preview model: may change
}
ALL_TIERS = {**TIERS, **CANDIDATE_TIERS}

MAX_OUTPUT_TOKENS = 2048  # reasoning models spend tokens "thinking" before they answer
MAX_OUTPUT_TOKENS_BY_KIND = {"code": 2048}
TEMPERATURE = 0.0

# Free-plan pacing (one worker per tier, so these are per tier).
MIN_SECONDS_BETWEEN_CALLS = 6.0   # keeps us under the 8K tokens/min limit
REQUEST_TIMEOUT_SECONDS = 90      # also used as the connection timeout (default is only 5s)

CODE_TIMEOUT_SECONDS = 10  # per MBPP solution when running unit tests

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
QUERIES_PATH = os.path.join(DATA_DIR, "queries.jsonl")
LOG_PATH = os.path.join(DATA_DIR, "log.jsonl")