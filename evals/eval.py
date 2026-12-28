"""Run from the project folder:  python -m evals.eval "what you changed"

Measures THREE layers separately:
  ROUTING   - did the router pick the right path?                 (cases with "route")
  RETRIEVAL - did the expected chunk(s)/listing(s) come back?    (cases with "expect")
  ANSWER    - is the final answer right? (found / contains / language)
A failure tells you WHICH layer to fix. Every run is appended to eval_history.csv.
"""
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

from evals.cases import CASES
from src.config import load_settings
from src.pipeline import create_pipeline
from src.prompts import PROMPT_VERSION

HISTORY_FILE = Path(__file__).parent / "eval_history.csv"

DELAY = 13           # router + answer = 2 LLM calls per question (Gemini free tier)
DELAY_WITH_HISTORY = 20  # + condense call


def check_retrieval(case, r):
    missing = [cid for cid in case.get("expect", []) if cid not in r["sources"]]
    return [f"not retrieved: {', '.join(missing)}"] if missing else []


def check_route(case, r):
    if "route" in case and r.get("route") != case["route"]:
        return [f"route={r.get('route')}, expected {case['route']}"]
    return []


def check_answer(case, r):
    problems = []
    if r["found"] != case["found"]:
        problems.append(f"found={r['found']}, expected {case['found']}")
    for word in case.get("contains", []):
        if word.lower() not in r["text"].lower():
            problems.append(f"missing '{word}'")
    if "language" in case and r["language"] != case["language"]:
        problems.append(f"language={r['language']}, expected {case['language']}")
    return problems


def run_with_retry(ask, case, attempts=2):
    """Network/API errors are infrastructure problems, not quality failures: retry once."""
    error = None
    for attempt in range(attempts):
        try:
            return ask(case["q"], history=case.get("history")), None
        except Exception as e:
            error = str(e)
            if attempt < attempts - 1:
                time.sleep(10)
    return None, error


def main():
    settings = load_settings()
    ask = create_pipeline(settings).ask
    data = settings.label(settings.listings_file)

    rt_pass = rt_total = ret_pass = ret_total = ans_pass = ans_total = errors = 0
    failures = []
    for i, case in enumerate(CASES, 1):
        r, error = run_with_retry(ask, case)
        if error:                               # excluded from quality scores
            errors += 1
            failures.append(f"ERR: {case['q']}")
            print(f" ERR                {i:>2}. {case['q']}\n        error: {error[:150]}")
            time.sleep(DELAY)
            continue

        rt_problems = check_route(case, r)
        ret_problems = check_retrieval(case, r)
        ans_problems = check_answer(case, r)

        if "route" in case:
            rt_total += 1
            rt_pass += not rt_problems
        if "expect" in case:
            ret_total += 1
            ret_pass += not ret_problems
        ans_total += 1
        ans_pass += not ans_problems

        rt_tag = "  -   " if "route" not in case else ("Rt:ok " if not rt_problems else "Rt:BAD")
        ret_tag = "  -  " if "expect" not in case else ("R:ok " if not ret_problems else "R:BAD")
        ans_tag = "A:ok " if not ans_problems else "A:BAD"
        label = f"[chat] {case['q']}" if case.get("history") else case["q"]
        print(f"{rt_tag} {ret_tag} {ans_tag} {i:>2}. {label}")
        if rt_problems or ret_problems or ans_problems:
            failures.append(case["q"])
            print(f"        got: {r['text'][:120]}")
            print(f"        why: {'; '.join(rt_problems + ret_problems + ans_problems)}")
            print(f"        standalone: {r.get('standalone')}")
            print(f"        route: {r.get('route')}  filters: {r.get('filters')}")
            print(f"        sources: {r['sources']}")
        time.sleep(DELAY_WITH_HISTORY if case.get("history") else DELAY)

    rt_score = f"{rt_pass}/{rt_total}"
    ret_score = f"{ret_pass}/{ret_total}"
    ans_score = f"{ans_pass}/{ans_total}"
    print(f"\nROUTING: {rt_score}   RETRIEVAL: {ret_score}   ANSWER: {ans_score}   ERRORS: {errors}   "
          f"(prompt {PROMPT_VERSION}, retrieval={settings.retrieval_mode}, k={settings.top_k}, data={data})")
    if errors:
        print("Errors are network/API failures, excluded from scores. Rerun to cover those cases.")

    note = sys.argv[1] if len(sys.argv) > 1 else ""
    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), PROMPT_VERSION, settings.retrieval_mode, f"k={settings.top_k}", data,
                                f"routing {rt_score}", f"retrieval {ret_score}", f"answer {ans_score}", f"errors {errors}", note, " | ".join(failures)])
    print(f"Saved to {HISTORY_FILE.name}")


if __name__ == "__main__":
    main()
