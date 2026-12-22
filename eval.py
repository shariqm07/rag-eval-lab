"""Run:  python eval.py "what you changed"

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

from rag import ask, PROMPT_VERSION, TOP_K
from listings import LISTINGS_FILE

DELAY = 13  # router + answer = 2 LLM calls per question (Gemini free tier)

CASES = [
    # --- single facts ---
    {"q": "What is the price of SK-101?", "route": "knowledge", "expect": ["listing:SK-101"], "found": True, "contains": ["8.5"]},
    {"q": "Is SK-101 negotiable?", "route": "knowledge", "expect": ["listing:SK-101"], "found": True, "contains": ["cash"]},
    {"q": "Can I pay in installments?", "route": "knowledge", "expect": ["frequently-asked-questions#0"], "found": True, "contains": ["25%"]},
    {"q": "How much commission do you charge?", "route": "knowledge", "expect": ["fees-and-policies#0"], "found": True, "contains": ["1%"]},
    {"q": "When is your office open?", "route": "knowledge", "expect": ["about-us#0"], "found": True, "contains": ["10"]},
    {"q": "Can I get my token back if I change my mind?", "route": "knowledge", "expect": ["fees-and-policies#0"], "found": True, "contains": ["forfeit"]},
    {"q": "How long does the transfer take?", "route": "knowledge", "expect": ["buying-process#4"], "found": True, "contains": ["30"]},
    {"q": "Is SK-105 still available?", "route": "knowledge", "expect": ["listing:SK-105"], "found": True, "contains": ["sold"]},
    {"q": "Can I visit a property on Sunday?", "route": "knowledge", "expect": ["buying-process#2"], "found": True, "contains": ["weekend"]},
    # --- language ---
    {"q": "SK-104 ki qeemat kya hai?", "route": "knowledge", "expect": ["listing:SK-104"], "found": True, "contains": ["12"], "language": "roman_urdu"},
    {"q": "ghar ki qeemat kya hai SK-104 ki?", "route": "knowledge", "expect": ["listing:SK-104"], "found": True, "contains": ["12"], "language": "roman_urdu"},
    # --- multi-item (need several listings at once) ---
    {"q": "What's the difference between SK-101 and SK-102?", "route": "knowledge", "expect": ["listing:SK-101", "listing:SK-102"], "found": True, "contains": ["8.5", "4.2"]},
    {"q": "Which properties are in Bahria Town?", "route": "listing_search", "expect": ["listing:SK-103", "listing:SK-105"], "found": True, "contains": ["SK-103", "SK-105"]},
    # --- aggregate (need ALL listings checked -> exact filter, not similarity) ---
    {"q": "What's the cheapest available house?", "route": "listing_search", "expect": ["listing:SK-102"], "found": True, "contains": ["SK-102"]},
    {"q": "Which available houses are under 5 crore?", "route": "listing_search", "expect": ["listing:SK-102"], "found": True, "contains": ["SK-102"]},
    # --- should refuse ---
    {"q": "Do you have properties in Karachi?", "found": False},
    {"q": "Karachi mein koi property hai?", "found": False, "language": "roman_urdu"},
    {"q": "What about its price?", "found": False},
    {"q": "Do you sell cars?", "found": False},
    {"q": "SK-999 ki price kya hai?", "found": False, "language": "roman_urdu"},
]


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


rt_pass = rt_total = ret_pass = ret_total = ans_pass = 0
failures = []
for i, case in enumerate(CASES, 1):
    try:
        r = ask(case["q"])
        rt_problems = check_route(case, r)
        ret_problems = check_retrieval(case, r)
        ans_problems = check_answer(case, r)
    except Exception as e:
        r = {"text": "", "sources": [], "route": None, "filters": None}
        rt_problems, ret_problems, ans_problems = [], [], [f"ERROR: {e}"]

    if "route" in case:
        rt_total += 1
        rt_pass += not rt_problems
    if "expect" in case:
        ret_total += 1
        ret_pass += not ret_problems
    ans_pass += not ans_problems

    rt_tag = "  -   " if "route" not in case else ("Rt:ok " if not rt_problems else "Rt:BAD")
    ret_tag = "  -  " if "expect" not in case else ("R:ok " if not ret_problems else "R:BAD")
    ans_tag = "A:ok " if not ans_problems else "A:BAD"
    print(f"{rt_tag} {ret_tag} {ans_tag} {i:>2}. {case['q']}")
    if rt_problems or ret_problems or ans_problems:
        failures.append(case["q"])
        print(f"        got: {r['text'][:120]}")
        print(f"        why: {'; '.join(rt_problems + ret_problems + ans_problems)}")
        print(f"        route: {r.get('route')}  filters: {r.get('filters')}")
        print(f"        sources: {r['sources']}")
    time.sleep(DELAY)

rt_score = f"{rt_pass}/{rt_total}"
ret_score = f"{ret_pass}/{ret_total}"
ans_score = f"{ans_pass}/{len(CASES)}"
print(f"\nROUTING: {rt_score}   RETRIEVAL: {ret_score}   ANSWER: {ans_score}   "
      f"(prompt {PROMPT_VERSION}, k={TOP_K}, data={LISTINGS_FILE})")

note = sys.argv[1] if len(sys.argv) > 1 else ""
with open("eval_history.csv", "a", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), PROMPT_VERSION, f"k={TOP_K}", LISTINGS_FILE,
                            f"routing {rt_score}", f"retrieval {ret_score}", f"answer {ans_score}", note, " | ".join(failures)])
print("Saved to eval_history.csv")