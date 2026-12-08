"""Ground-truth scoring (no LLM judge needed). Returns quality in {0.0, 1.0}.

kinds:
  mcq     gold = letter                  -> match the letter after 'Answer:'
  numeric gold = number string           -> numeric match after 'Answer:'
  qa      gold = list of accepted answers -> normalized match after 'Answer:'
  code    gold = {"tests": [...], "setup": "..."} -> run the unit tests

SECURITY NOTE (code): model-written code is executed in a separate Python
process with a timeout, a scrubbed environment (no API keys), a temp working
directory, a simple denylist, and memory limits on Linux/macOS. That is
reasonable for MBPP-style benchmark tasks but it is NOT a hard sandbox. On
Windows there are no memory limits; for stronger isolation run generate_log.py
inside Docker or WSL.
"""
import os
import re
import string
import subprocess
import sys
import tempfile
import unicodedata

_ANSWER_RE = re.compile(r"answer\s*[:=]\s*(.+)", re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _final_answer_text(response: str) -> str:
    """Text after the LAST 'Answer:' marker, or '' if the model never gave one."""
    matches = _ANSWER_RE.findall(response or "")
    return matches[-1].strip() if matches else ""


# ---------------- numeric / mcq ----------------
def score_numeric(response: str, gold: str) -> float:
    text = _final_answer_text(response).replace("$", "")
    nums = _NUM_RE.findall(text)
    if not nums:
        return 0.0
    try:
        pred = float(nums[-1].replace(",", "").rstrip("."))
        return 1.0 if abs(pred - float(gold)) < 1e-6 else 0.0
    except ValueError:
        return 0.0


def score_mcq(response: str, gold_letter: str) -> float:
    text = _final_answer_text(response).upper()
    m = re.search(r"\b([A-E])\b", text)
    return 1.0 if m and m.group(1) == gold_letter.upper() else 0.0


# ---------------- short-answer QA ----------------
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def _normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def score_qa(response: str, aliases, lenient: bool = True) -> float:
    """Exact match against any accepted answer after normalization.
    If lenient, a short prediction (<= 8 words) that contains an accepted answer
    as whole words also counts (e.g. 'It was Abraham Lincoln')."""
    pred = _normalize(_final_answer_text(response))
    if not pred:
        return 0.0
    for a in aliases:
        an = _normalize(a)
        if not an:
            continue
        if pred == an:
            return 1.0
        if lenient and len(pred.split()) <= 8 and re.search(rf"\b{re.escape(an)}\b", pred):
            return 1.0
    return 0.0


# ---------------- code (unit tests) ----------------
_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNSAFE_RE = re.compile(
    r"\b(subprocess|socket|shutil|ctypes|rmtree|__import__)\b"
    r"|os\s*\.\s*(system|remove|unlink|rmdir|removedirs|popen|kill|environ)"
    r"|\bopen\s*\("
)
_ENV_KEEP = {"SYSTEMROOT", "SYSTEMDRIVE", "PATH", "TEMP", "TMP"}
_PRELUDE = (
    "try:\n"
    "    import resource as _r\n"
    "    _r.setrlimit(_r.RLIMIT_AS, (2**31, 2**31))\n"
    "except Exception:\n"
    "    pass\n"
)


def extract_code(response: str) -> str:
    response = (response or "").replace("\r\n", "\n").replace("\r", "\n")
    blocks = _FENCE_RE.findall(response)
    if blocks:
        with_defs = [b for b in blocks if re.search(r"^\s*(def|class)\s", b, re.M)]
        return (with_defs or blocks)[-1]
    return response


def run_code(response: str, gold: dict, timeout: float = 10):
    """Returns (score, reason). reason: ok | no code | unsafe | timeout | error: ..."""
    code = extract_code(response)
    if not code.strip():
        return 0.0, "no code"
    if _UNSAFE_RE.search(code):
        return 0.0, "unsafe"
    script = _PRELUDE + (gold.get("setup") or "") + "\n" + code + "\n\n" + "\n".join(gold["tests"]) + "\n"
    script = script.replace("\r\n", "\n").replace("\r", "\n")  # MBPP text uses CRLF in places
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "run.py")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(script)
        env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_KEEP}
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, env=env,
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 0.0, "timeout"
        if r.returncode == 0:
            return 1.0, "ok"
        tail = r.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["nonzero exit"]
        return 0.0, "error: " + tail[0][:150]


def score_code(response: str, gold: dict, timeout: float = 10) -> float:
    return run_code(response, gold, timeout)[0]


# ---------------- dispatcher ----------------
def score(kind: str, response: str, gold) -> float:
    if kind == "numeric":
        return score_numeric(response, gold)
    if kind == "mcq":
        return score_mcq(response, gold)
    if kind == "qa":
        return score_qa(response, gold)
    if kind == "code":
        try:
            import config
            timeout = config.CODE_TIMEOUT_SECONDS
        except Exception:
            timeout = 10
        return score_code(response, gold, timeout=timeout)
    raise ValueError(f"unknown kind: {kind}")


if __name__ == "__main__":
    # numeric / mcq
    assert score("numeric", "so 18 + 5 = 23.\nAnswer: 23", "23") == 1.0
    assert score("numeric", "Answer: $1,234.00", "1234") == 1.0
    assert score("numeric", "Answer: 24", "23") == 0.0
    assert score("numeric", "I think it is 23", "23") == 0.0  # no marker -> wrong
    assert score("mcq", "Reasoning...\nAnswer: B", "B") == 1.0
    assert score("mcq", "Answer: (c)", "C") == 1.0
    assert score("mcq", "Answer: A", "B") == 0.0
    assert score("mcq", "", "B") == 0.0

    # qa
    aliases = ["Eiffel Tower", "Tour Eiffel"]
    assert score("qa", "It is in Paris.\nAnswer: The Eiffel Tower.", aliases) == 1.0
    assert score("qa", "Answer: tour eiffel", aliases) == 1.0
    assert score("qa", "Answer: It was the Eiffel Tower in Paris", aliases) == 1.0  # lenient
    assert score("qa", "Answer: Statue of Liberty", aliases) == 0.0
    assert score("qa", "The Eiffel Tower", aliases) == 0.0  # no marker
    assert score("qa", "Answer: Café", ["Cafe"]) == 1.0  # accents ignored
    long_ramble = "Answer: " + "well " * 10 + "Eiffel Tower"
    assert score("qa", long_ramble, aliases) == 0.0  # lenient only for short answers

    # code
    gold = {"tests": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"], "setup": ""}
    good = "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```\nTry add(1, 2)."
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    syntax = "```python\ndef add(a, b)\n    return a + b\n```"
    loop = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
    unsafe = "```python\nimport subprocess\ndef add(a, b):\n    return a + b\n```"
    two_blocks = ("```python\ndef add(a, b):\n    return a + b\n```\nExample:\n"
                  "```python\nprint(add(1, 2))\n```")
    assert score_code(good, gold) == 1.0
    assert score_code(bad, gold) == 0.0
    assert score_code(syntax, gold) == 0.0
    assert score_code(loop, gold, timeout=3) == 0.0
    assert score_code(unsafe, gold) == 0.0
    assert score_code(two_blocks, gold) == 1.0
    assert score_code("I can't write that.", gold) == 0.0
    assert score_code("def add(a, b):\n    return a + b", gold) == 1.0  # no fences
    crlf = "```python\r\ndef add(a, b):\r\n    return a + b\r\n```"
    assert score_code(crlf, gold) == 1.0
    assert run_code(bad, gold)[1].startswith("error")
    assert run_code(loop, gold, timeout=3)[1] == "timeout"
    print("scoring self-test passed")