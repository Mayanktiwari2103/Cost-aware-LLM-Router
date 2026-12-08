"""Step 11: the demo page.  Run:   streamlit run app.py

  * Ask your own question, or pick one from the dataset (familiar ID test or unseen OOD).
  * The router picks small / medium / large and shows why.
  * The chosen model answers (live on Groq, or from the saved answers for dataset questions).
  * Dataset questions are graded against the correct answer; every question shows the cost,
    the time, and what always using the large model would have cost.

Safety net (the cascade), all decided WITHOUT the correct answer:
    ran out of tokens          -> ask large            (Step 13)
    code fails its own tests   -> ask large            (Step 14)
    answer cannot be read      -> ask the SAME model again for just the final line (Step 15);
                                  only if it is still unreadable do we ask large

The Groq key is read from the terminal (export GROQ_API_KEY=...) -- never typed into the page.
Without a key the page still works for dataset questions using the saved answers.
"""
import json
import os
import random

import pandas as pd
import streamlit as st

import importlib

import route as _route
from baselines import RESULTS_DIR, run_all

if getattr(_route, "_loaded_mtime", None) != os.path.getmtime(_route.__file__):   # route.py was edited
    _route = importlib.reload(_route)                                          # while the app ran
    _route._loaded_mtime = os.path.getmtime(_route.__file__)
DEMO_LAMBDAS, DEMO_MUS, own_prompt = _route.DEMO_LAMBDAS, _route.DEMO_MUS, _route.own_prompt
from scoring import _final_answer_text

st.set_page_config(page_title="Cost-aware LLM router", layout="wide")
TIER_MODEL = {"small": "allam-2-7b", "medium": "gpt-oss-20b", "large": "gpt-oss-120b"}
SPLITS = {"Familiar types (ID test)": "id_test", "Unseen datasets (OOD)": "ood"}
LAM_LABEL = {0.1: "Quality first (λ=0.1)", 0.5: "Balanced (λ=0.5)", 1: "Save the most (λ=1)"}
MU_LABEL = {0: "Don't care (μ=0)", 0.1: "A little (μ=0.1)", 0.25: "A lot (μ=0.25)"}


# The router is kept in memory between clicks. Keying it on route.py's last-edit time makes a running
# app rebuild it after route.py changes (otherwise an old router object can miss new methods).
ROUTE_VERSION = os.path.getmtime(os.path.join(os.path.dirname(os.path.abspath(__file__)), "route.py"))


@st.cache_resource(show_spinner="Loading the router (first time only, a few seconds)...")
def load_router(version=ROUTE_VERSION):
    import importlib
    import route
    importlib.reload(route)                  # a running app picks up the edited route.py, not the old copy
    r = route.Router()
    r.feature_sets(["warm up"])              # loads the embedding model now, not on the first question
    return r


@st.cache_data(show_spinner=False)
def overview_tables():
    r = load_router(ROUTE_VERSION)
    lin = json.load(open(os.path.join(RESULTS_DIR, "linucb_results.json")))
    safe = json.load(open(os.path.join(RESULTS_DIR, "ood_router_results.json")))
    rows = []
    for split, label in (("id_test", "ID test"), ("ood", "OOD")):
        b = run_all(r.t, 0.5, splits=(split,))[split]
        for name in ("always-small", "always-medium", "always-large", "rule", "oracle"):
            rows.append(dict(test=label, policy=name, score=f"{b[name]['reward']:.3f}",
                             correct=f"{b[name]['accuracy']:.1%}", cost_vs_large=f"{b[name]['cost_vs_large']:.0%}"))
        for name, res in (("main router", lin), ("safe router", safe)):
            s = res["0.5"][split]
            rows.append(dict(test=label, policy=name,
                             score=f"{s['reward'][0]:.3f} ± {s['reward'][1]:.3f}",
                             correct=f"{s['accuracy'][0]:.1%}", cost_vs_large=f"{s['cost_vs_large'][0]:.0%}"))
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def speed_table():
    res = json.load(open(os.path.join(RESULTS_DIR, "latency_results.json")))
    rows = []
    for split, label in (("id_test", "ID test"), ("ood", "OOD")):
        b = res["0.1|0"]["baselines"][split]["always-large"]
        rows.append(dict(test=label, policy="always-large", correct=f"{b['accuracy']:.1%}",
                         cost_vs_large="100%", avg_time=f"{b['seconds']:.2f} s"))
        for mu in DEMO_MUS:
            r = res[f"0.1|{mu}"]["router"][split]
            rows.append(dict(test=label, policy=f"router, speed {MU_LABEL[mu]}", correct=f"{r['accuracy'][0]:.1%}",
                             cost_vs_large=f"{r['cost_vs_large'][0]:.0%}", avg_time=f"{r['seconds'][0]:.2f} s"))
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def retry_table():
    res = json.load(open(os.path.join(RESULTS_DIR, "retry_results.json")))
    rows = []
    for lam in ("0.1", "0.5"):
        for split, label in (("id_test", "ID test"), ("ood", "OOD")):
            for name in ("router", "router+retry", "always-large"):
                r = res[lam][split][name]
                g = (lambda k: r[k][0]) if isinstance(r["reward"], list) else (lambda k: r[k])
                rows.append(dict(setting=LAM_LABEL[float(lam)], test=label, policy=name,
                                 score=f"{g('reward'):.3f}", correct=f"{g('accuracy'):.1%}",
                                 cost_vs_large=f"{g('cost_vs_large'):.0%}", retried=f"{g('retried'):.1%}"))
    return pd.DataFrame(rows)


def test_check_table():
    path = os.path.join(RESULTS_DIR, "test_check_results.json")
    if not os.path.exists(path):
        return None
    res = json.load(open(path))
    rows = []
    for lam in ("0.1", "0.5", "1"):
        for name in ("router", "router+retry", "router+retry+tests", "always-large"):
            r = res[lam]["mbpp"][name]
            g = (lambda k: r[k][0]) if isinstance(r["reward"], list) else (lambda k: r[k])
            rows.append(dict(setting=LAM_LABEL[float(lam)], policy=name, correct=f"{g('accuracy'):.1%}",
                             cost_vs_large=f"{g('cost_vs_large'):.0%}", time=f"{g('seconds'):.2f} s",
                             asked_large_again=f"{g('escalated'):.1%}"))
    return pd.DataFrame(rows)


def repair_table():
    """Step 15: how often asking the same model again for just the final line fixed the answer."""
    path = os.path.join(RESULTS_DIR, "reformat_results.json")
    if not os.path.exists(path):
        return None
    res = json.load(open(path))
    rows = []
    for src, b in sorted(res.get("per_source", {}).items()):
        rows.append(dict(source=src, unreadable=b["n"], repaired=b["ok"],
                         rate=f"{100.0 * b['ok'] / b['n']:.0f}%"))
    t = res.get("total")
    if t:
        rows.append(dict(source="TOTAL", unreadable=t["n"], repaired=t["ok"],
                         rate=f"{100.0 * t['ok'] / t['n']:.0f}%"))
    return pd.DataFrame(rows)


router = load_router(ROUTE_VERSION)
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    lam = st.select_slider("Cost vs quality", options=DEMO_LAMBDAS, value=0.5, format_func=lambda v: LAM_LABEL[v])
    mu = st.select_slider("How much does speed matter?", options=DEMO_MUS, value=0,
                          format_func=lambda v: MU_LABEL[v],
                          help="Adds a penalty for slow answers to the router's score (Step 12).")
    which = st.radio("Router", ["main", "safe"], format_func=lambda v: {
        "main": "Main router (LinUCB)", "safe": "Safe router (uses the rule when unsure)"}[v])
    retry = True                        # Step 13: always on (user's choice, 2026-11-30)
    st.caption("Safety net: if the chosen model runs out of tokens without answering, or its code fails "
               "the tests written in the question, large answers instead. If its answer simply cannot be "
               "read (no final answer line), the same model is asked again for just the final line, which "
               "is far cheaper than going bigger. Every call made is paid for. The app remembers failures, "
               "so next time that question skips the model that failed.")
    n_mem = len(router.memory)
    if n_mem:
        st.caption(f"Remembered failures: {n_mem} question{'s' if n_mem > 1 else ''}")
        if st.button("Forget remembered failures"):
            router.forget_all()
            st.rerun()
    st.divider()
    if router.has_key():
        st.success("Groq key found: live answers on")
    else:
        st.warning("No Groq key in this terminal: live answers off. Stop the app, run "
                   "`export GROQ_API_KEY=...`, then `streamlit run app.py` again.")
    st.divider()
    tally_box = st.container()          # filled at the END of the script, after this run's answer


def show_tally():
    with tally_box:
        st.header("This session")
        h = st.session_state.history
        if not h:
            st.caption("Ask a question to start the tally.")
            return
        spent = sum(x["cost"] for x in h)
        large = sum(x["large_cost"] for x in h)
        graded = [x["correct"] for x in h if x["correct"] is not None]
        st.metric("Questions", len(h))
        share = 1 - spent / large if large else 0
        st.metric("Cost", f"${spent:.6f}",
                  (f"{share:.0%} cheaper than always large" if share >= 0 else f"{-share:.0%} more than always large")
                  if large else None, delta_color="normal" if share >= 0 else "inverse", delta_arrow="off")
        st.caption(f"Always large would have cost ${large:.6f}")
        if graded:
            st.metric("Correct (dataset questions)", f"{sum(graded)}/{len(graded)}")
        avg, avg_large = (sum(x.get(k) or 0 for x in h) / len(h) for k in ("seconds", "large_seconds"))
        st.metric("Average answer time", f"{avg:.2f} s",
                  f"always large ≈ {avg_large:.2f} s" if avg_large else None, delta_color="off", delta_arrow="off")
        if st.button("Reset session"):
            st.session_state.history = []
            st.rerun()


st.title("Cost-aware LLM router")
st.caption("A contextual-bandit router (LinUCB) picks the cheapest model likely to answer well: "
           "small = allam-2-7b, medium = gpt-oss-20b, large = gpt-oss-120b (all on Groq).")
tab_ask, tab_results = st.tabs(["Ask a question", "Results overview"])


def short(text, n=120):
    """One line for the question dropdown: whole words only, '…' when shortened (full text shows below)."""
    text = " ".join(text.split())
    if len(text) <= n:
        return text
    cut = text[:n].rsplit(" ", 1)[0].rstrip(" ,.;:")
    if len(cut) > 2 and cut[-2] == " " and cut[-1].isupper():      # drop a dangling option letter "A"
        cut = cut[:-2]
    return cut.rstrip(" ,.;:") + " …"


def maybe_retry(a, get_large, text, tests_from=None, get_repair=None, kind=None):
    """Safety net before the answer is shown. If the routed model (not large)...
      Step 13: ran out of tokens, or
      Step 14: wrote code that fails the `assert` tests shown in the question,
    then large is asked. If instead
      Step 15: its answer simply cannot be read,
    the SAME model is asked again for just the final line (much cheaper); large is asked only if
    the second try still cannot be read. Every call made is paid for, and the failure is
    remembered (Step 13b).

    Nothing here looks at the correct answer -- a repaired answer is accepted because it is now
    READABLE, not because it is right. That is exactly what cascade.py measured."""
    if not retry or a["tier"] == "large":
        if a["tier"] == "large":
            a["test"] = router.test_check(tests_from or text, a["answer"])
        return a

    why = None
    if router.ran_out(a):
        why = "ran out of tokens"
        st.warning(f"{a['tier'].capitalize()} ran out of tokens without answering "
                   f"(${a['cost']:.6f}, {a['seconds']:.2f} s wasted). Retrying on large...")
    else:
        test = router.test_check(tests_from or text, a["answer"])
        if test is not None and not test["passed"]:
            why = "failed the question's tests"
            st.warning(f"{a['tier'].capitalize()}'s code failed the question's own {test['n_tests']} tests "
                       f"({test['reason'][:120]}), so it was not shown (${a['cost']:.6f}, {a['seconds']:.2f} s "
                       "spent). Asking large...")
        else:
            reason = router.unreadable(a["answer"], kind, tests_from or text)
            if reason is None:                       # nothing looks wrong: show it
                a["test"] = test
                return a
            # Step 15: try the cheap repair before paying for a bigger model.
            rep = None
            if get_repair is not None:
                with st.spinner(f"{a['tier'].capitalize()}'s answer could not be read ({reason}). "
                                "Asking the same model again for just the final line..."):
                    rep = get_repair(a["answer"])
            if rep is not None:
                merged = router.merge_repair(a, rep)
                still = router.unreadable(rep["answer"], kind, tests_from or text)
                if still is None:
                    st.info(f"{a['tier'].capitalize()}'s answer could not be read ({reason}), so it was asked "
                            f"again for just the final line. That second call cost ${rep['cost']:.6f} — "
                            "about a twelfth of a large call.")
                    merged["test"] = router.test_check(tests_from or text, rep["answer"])
                    merged["repair_reason"] = reason
                    return merged
                a = merged                            # repair failed: keep paying for it, then escalate
                why = f"could not be read even after being asked again ({still})"
                st.warning(f"The second try still could not be read ({still}). Asking large...")
            else:
                why = f"wrote an answer that could not be read ({reason})"
                st.warning(f"{a['tier'].capitalize()}'s answer could not be read ({reason}) "
                           f"(${a['cost']:.6f} spent). Asking large...")

    router.remember_ran_out(text, a["tier"], why)
    with st.spinner("Asking large..."):
        big = get_large()
    merged = router.merge_retry(a, big, why)
    merged["test"] = router.test_check(tests_from or text, big["answer"])
    return merged


def answer_title(a):
    if a.get("retried_from"):
        return f"Answer from large (asked after {a['retried_from']} {a.get('retried_because', 'ran out of tokens')})"
    if a.get("repaired"):
        return f"Answer from {a['tier']} (asked again for the final line)"
    return f"Answer from {a['tier']}"


def show_decision(d):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Router picked", d["tier"], TIER_MODEL[d["tier"]], delta_color="off", delta_arrow="off")
    c2.metric("Rule would pick", d["rule"])
    c3.metric("Familiarity", f"{d['familiarity']:.2f}", "looks familiar" if d["familiar"] else "looks new",
              delta_color="normal" if d["familiar"] else "inverse", delta_arrow="off")
    c4.metric("Question type", d["task_types"][0][0], f"{d['task_types'][0][1]:.0%} match",
              delta_color="off", delta_arrow="off")
    if d["tier"] != d["first_choice"]:
        st.info(f"Memory: {d['first_choice']} {d['skipped_why']} on this exact question before, so the router "
                f"skipped it and went straight to {d['tier']}.")
    if d["gated"]:
        st.info("This question looks unlike the training questions, so the safe router used the rule's choice.")
    with st.expander("Why this model? (the router's estimated score for each model)"):
        st.bar_chart(pd.DataFrame({"estimated score": d["estimates"]}))
        st.caption("Estimated score = chance of a correct answer minus the cost penalty for the chosen setting. "
                   "The router picks the highest bar. Question-type matches: "
                   + ", ".join(f"{n} {v:.0%}" for n, v in d["task_types"]))


def show_answer(a, correct=None, gold=None):
    final = _final_answer_text(a["answer"])
    if correct is not None:
        (st.success if correct else st.error)(
            ("Correct" if correct else "Wrong") + (f"  ·  correct answer: {gold}" if gold is not None else ""))
    if final:
        st.markdown(f"**Final answer:** {final}")
    if a.get("finish_reason") == "length":
        st.warning("The model ran out of tokens before finishing (counted as wrong).")
    t = a.get("test")
    if t:
        (st.caption if t["passed"] else st.warning)(
            f"Test check: the code {'passed' if t['passed'] else 'FAILED'} the {t['n_tests']} tests "
            "shown in the question" + ("." if t["passed"] else f" ({t['reason'][:120]})."))
    if a.get("repaired") and a.get("first_answer") is not None:
        with st.expander(f"First try, before the repair ({a.get('repair_reason', 'could not be read')})"):
            st.markdown(a["first_answer"] or "_(empty response)_")
    with st.expander("Full response", expanded=not final):
        st.markdown(a["answer"] or "_(empty response)_")


def show_costs(a, large_cost, large_seconds, large_label):
    c1, c2, c3 = st.columns(3)
    c1.metric("Cost of this answer", f"${a['cost']:.6f}")
    saved = 1 - a["cost"] / large_cost if large_cost else 0
    c2.metric(f"Always large ({large_label})", f"${large_cost:.6f}",
              f"saved {saved:.0%}" if saved > 0 else (f"{-saved:.0%} more than large" if saved < 0 else "no saving"),
              delta_color="normal" if saved > 0 else ("inverse" if saved < 0 else "off"), delta_arrow="off")
    if a.get("retried_from"):
        c1.caption(f"= {a['retried_from']}'s failed try ${a['first_cost']:.6f} + large ${a['large_cost']:.6f}"
                   + (f" (the failed try includes a ${a['repair_cost']:.6f} repair)"
                      if a.get("repaired") and a.get("repair_cost") else ""))
    elif a.get("repaired"):
        c1.caption(f"= first try ${a['first_try_cost']:.6f} + repair ${a['repair_cost']:.6f}")
    c3.metric("Answer time", f"{a['seconds']:.2f} s",
              (f"large took {large_seconds:.2f} s" if large_label != "estimate"
               else f"large usually ≈ {large_seconds:.2f} s"), delta_color="off", delta_arrow="off")


# ------------------------------------------------------------------ ask tab
with tab_ask:
    mode = st.radio("Question", ["My own question", "A question from the dataset"], horizontal=True)

    if mode == "My own question":
        q = st.text_area("Type any question", height=110,
                         placeholder="e.g. Write a Python function that checks whether a word is a palindrome.")
        compare = st.checkbox("Also ask the large model, to compare (one extra API call)")
        go = st.button("Route and answer", type="primary", disabled=not q.strip())
        if go:
            qt = q.strip()
            d = router.decide(qt, lam, which, mu)
            show_decision(d)
            if not router.has_key():
                st.error("Live answers need GROQ_API_KEY in the terminal that started the app.")
            else:
                try:
                    with st.spinner(f"Asking {d['tier']} ({TIER_MODEL[d['tier']]})..."):
                        a = router.ask(d["tier"], own_prompt(qt))
                    a = maybe_retry(
                        a, lambda: router.ask("large", own_prompt(qt)), qt,
                        get_repair=lambda prev: router.ask(
                            d["tier"], _route.repair_prompt(qt, prev, None, qt)))
                    st.subheader(answer_title(a))
                    show_answer(a)
                    if a.get("retried_from"):
                        large_cost, large_s = a["large_cost"], a["large_seconds"]
                        show_costs(a, large_cost, large_s, "measured")
                    elif compare and d["tier"] != "large":
                        with st.spinner("Asking large for comparison..."):
                            big = router.ask("large", own_prompt(qt))
                        show_costs(a, big["cost"], big["seconds"], "measured")
                        with st.expander("Large model's answer"):
                            st.markdown(big["answer"])
                        large_cost, large_s = big["cost"], big["seconds"]
                    else:
                        if d["tier"] == "large":
                            large_cost, large_s = a["cost"], a["seconds"]
                        else:
                            large_cost = router.estimate_large_cost(a["prompt_tokens"])
                            large_s = router.typical_seconds["large"]
                        show_costs(a, large_cost, large_s, "same" if d["tier"] == "large" else "estimate")
                        if d["tier"] != "large":
                            st.caption("The large-model cost and time are estimates (typical large answer length, "
                                       "median large time in our log). Tick the box above to measure them.")
                    st.caption("No answer key exists for your own question, so it cannot be graded automatically."
                               + ("" if a.get("test") else " Tip: add `assert ...` test lines to a coding "
                                  "question and the app will check the code before showing it."))
                    st.session_state.history.append(dict(cost=a["cost"], large_cost=large_cost,
                                                         seconds=a["seconds"], large_seconds=large_s, correct=None))
                except Exception as e:                       # rate limit, network, daily cap...
                    st.error(f"Groq call failed: {e}")

    else:
        c1, c2 = st.columns(2)
        split_label = c1.selectbox("Test set", list(SPLITS))
        split = SPLITS[split_label]
        sources = sorted({router.t.source[router.t.row[i]] for i in router.dataset_ids(split)})
        source = c2.selectbox("Source", sources)
        ids = router.dataset_ids(split, source)
        key = f"pick_{split}_{source}"
        if key not in st.session_state:
            st.session_state[key] = ids[0]
        if st.button("Random question"):
            st.session_state[key] = random.choice(ids)
        qid = st.selectbox("Question", ids, key=key,
                           format_func=lambda i: f"{i}: {short(router.question_of(i))}")
        st.text(router.question_of(qid)[:1500])
        live = st.radio("Answers", ["Saved answers (no API calls)", "Ask live on Groq"], horizontal=True,
                        disabled=not router.has_key(), index=0)
        if st.button("Route and answer", type="primary"):
            d = router.decide(router.question_of(qid), lam, which, mu)
            show_decision(d)
            big = router.saved_answer(qid, "large")
            kind = router.queries[qid]["kind"]
            prompt = router.queries[qid]["prompt"]
            try:
                if live.startswith("Ask live") and router.has_key():
                    with st.spinner(f"Asking {d['tier']} ({TIER_MODEL[d['tier']]})..."):
                        a = router.ask(d["tier"], prompt, kind)
                    a = maybe_retry(
                        a, lambda: router.ask("large", prompt, kind),
                        router.question_of(qid), prompt,
                        get_repair=lambda prev: router.ask(
                            d["tier"], _route.repair_prompt(prompt, prev, kind), kind),
                        kind=kind)
                    correct = router.grade(qid, a["answer"])
                else:
                    first = router.saved_answer(qid, d["tier"])
                    a = maybe_retry(
                        first, lambda: router.saved_answer(qid, "large"),
                        router.question_of(qid), prompt,
                        get_repair=lambda prev, t=first["tier"]: router.saved_repair(qid, t),
                        kind=kind)
                    correct = a["correct"]
                st.subheader(answer_title(a))
                show_answer(a, correct, router.gold_of(qid))
                show_costs(a, big["cost"], big["seconds"], "saved answer")
                st.session_state.history.append(dict(cost=a["cost"], large_cost=big["cost"], seconds=a["seconds"],
                                                     large_seconds=big["seconds"], correct=correct))
                st.markdown("**What each model did on this question** (saved outcome table)")
                st.table(pd.DataFrame([{
                    "model": f"{t} ({TIER_MODEL[t]})", "correct": "yes" if s["correct"] else "no",
                    "cost $": f"{s['cost']:.6f}", "time s": f"{s['seconds']:.2f}",
                    "note": "ran out of tokens before answering" if s["finish_reason"] == "length"
                            else (f"could not be read ({router.unreadable(s['answer'], kind, prompt)})"
                                  if router.unreadable(s["answer"], kind, prompt) else ""),
                    "router's pick": "←" if t == d["tier"] else ""}
                    for t, s in ((t, router.saved_answer(qid, t)) for t in ("small", "medium", "large"))]))
            except Exception as e:
                st.error(f"Groq call failed: {e}")

# ------------------------------------------------------------------ results tab
with tab_results:
    st.subheader("Test results at λ = 0.5 (average of 20 training runs)")
    st.caption("Score = correct (1 or 0) minus 0.5 × cost relative to the large model. "
               "OOD = arc_challenge, MBPP, TriviaQA: datasets the router never trained on.")
    st.dataframe(overview_tables(), hide_index=True, width="stretch")
    st.subheader("Speed setting (Step 12)")
    st.caption("Score now also subtracts μ × answer time relative to the large model. "
               "Times are the real logged Groq times. Router settings: λ = 0.1 (quality first).")
    st.dataframe(speed_table(), hide_index=True, width="stretch")
    st.subheader("Retry on large (Step 13)")
    st.caption("If the routed model runs out of tokens, large is asked and both calls are paid for. "
               "Average of 20 training runs, speed ignored.")
    st.dataframe(retry_table(), hide_index=True, width="stretch")
    tc = test_check_table()
    if tc is not None:
        st.subheader("Test check on code questions (Step 14, MBPP only)")
        st.caption("If the chosen model's code fails the tests written in the question, large is asked. "
                   "Caveat: on MBPP the visible tests are the same tests we grade with, so this is a best case. "
                   "HumanEval hides its tests, so it gets no check.")
        st.dataframe(tc, hide_index=True, width="stretch")
    rp = repair_table()
    if rp is not None:
        st.subheader("Repair instead of escalate (Step 15)")
        st.caption("141 of small's answers cannot be read at all -- no final answer line, or no letter where "
                   "a letter was needed -- so the scorer marks them wrong even when the right answer is in the "
                   "text. Asking the same model again for just the final line fixed 53% of them, for about a "
                   "twelfth of what a large call costs. It works on knowledge questions and barely at all on "
                   "maths, where there was no answer to restate.")
        st.dataframe(rp, hide_index=True, width="stretch")
    for img, cap in (("latency.png", "Speed vs accuracy as the speed weight μ rises"),
                     ("far_vs_near_ood.png", "Unseen datasets: before and after adding HumanEval + NQ to training"),
                     ("cost_quality.png", "Accuracy vs cost as the setting λ changes"),
                     ("cascade_part2.png", "Cascading on top of the router (Step 15)"),
                     ("adaptation.png", "Learning on the job over the OOD stream")):
        path = os.path.join(RESULTS_DIR, img)
        if os.path.exists(path):
            st.image(path, caption=cap)

show_tally()