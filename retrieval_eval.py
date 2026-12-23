"""Run:  python retrieval_eval.py "what you changed"

Tests ONE layer, retrieval, in isolation. No chat-model calls, only query embeddings,
so it is cheap and fast enough to run after every retrieval change.

Cases used: golden-set cases that go to the knowledge path, have expected IDs and have no history.
  - listing_search cases skip the retriever (exact filter in listings.py)
  - multi-turn cases need the condense LLM call to produce the question that gets retrieved

Both modes run on the same questions, so the comparison is side by side:
  RECALL@k  every expected ID is in the top k
  MRR       1 / rank of the first expected ID (1.0 = always ranked first)
"""
import csv
import sys
import time
from datetime import datetime

from rag import retrieve, TOP_K
from listings import LISTINGS_FILE
from eval_cases import CASES

MODES = ["vector", "hybrid"]
DELAY = 4   # free tier: 100 embed requests/min, and the 60-listing index alone uses ~70

cases = [c for c in CASES
         if c.get("expect") and not c.get("history") and c.get("route", "knowledge") == "knowledge"]


def ranks_of(expected, ids):
    return [ids.index(e) + 1 if e in ids else None for e in expected]


totals = {m: {"hits": 0, "rr": 0.0} for m in MODES}
changed = []
print(f"{'':>3}  {'vector':<8} {'hybrid':<8} question")
for i, case in enumerate(cases, 1):
    row = {}
    for mode in MODES:
        ids = [d.metadata["id"] for d in retrieve(case["q"], k=TOP_K, mode=mode)]
        ranks = ranks_of(case["expect"], ids)
        hit = all(r is not None for r in ranks)
        found = [r for r in ranks if r is not None]
        totals[mode]["hits"] += hit
        totals[mode]["rr"] += 1 / min(found) if found else 0.0
        row[mode] = (hit, ranks, ids)

    tags = ["ok" if row[m][0] else "MISS" for m in MODES]
    print(f"{i:>3}. {tags[0]:<8} {tags[1]:<8} {case['q']}")
    for mode in MODES:
        hit, ranks, ids = row[mode]
        if not hit:
            print(f"        {mode}: expected {case['expect']} ranks {ranks}, got {ids}")
    if row["vector"][0] != row["hybrid"][0]:
        changed.append(f"{case['q']} ({'fixed' if row['hybrid'][0] else 'broke'})")
    time.sleep(DELAY)

n = len(cases)
summary = {m: (f"{totals[m]['hits']}/{n}", f"{totals[m]['rr'] / n:.2f}") for m in MODES}
print()
for m in MODES:
    print(f"{m:<7} RECALL@{TOP_K}: {summary[m][0]:<6} MRR: {summary[m][1]}")
print(f"(data={LISTINGS_FILE})")
if changed:
    print("Hybrid vs vector:", "; ".join(changed))

note = sys.argv[1] if len(sys.argv) > 1 else ""
with open("retrieval_history.csv", "a", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), f"k={TOP_K}", LISTINGS_FILE,
                            *(f"{m} recall {summary[m][0]} mrr {summary[m][1]}" for m in MODES),
                            note, " | ".join(changed)])
print("Saved to retrieval_history.csv")
