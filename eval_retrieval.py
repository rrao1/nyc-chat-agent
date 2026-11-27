"""
NYC 311 chatbot: RETRIEVAL EVAL. Tests search on its own (no Claude calls, free, seconds).

    golden_set.json  ->  rag_index_search(question)  ->  is an expected KA number in the top 3?

Metric: RECALL@3 = % of questions where a correct article appears in the top 3 results.
Broken down by question type (easy / paraphrase / typo_casual) to show WHERE search breaks.
"no_answer" questions (off-topic) should come back empty; anything returned is a false hit.

Run (from this folder):
    python3 eval_retrieval.py
Re-run after every search change (embeddings, hybrid, stopwords...) and compare the numbers.
"""

import json
import os
from collections import defaultdict

os.environ.setdefault("ANTHROPIC_API_KEY", "not-needed-for-this-eval")   # importing chatbot_311 creates a client; no calls are made
from chatbot_311 import rag_index_search, TOP_K

golden = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set.json")))

hits = defaultdict(int)          # type -> how many passed
totals = defaultdict(int)        # type -> how many questions
misses = []

for item in golden:
    results = rag_index_search(item["question"])
    returned = [r["url"].split("kanumber=")[-1] for r in results]          # KA numbers in the top K, in rank order
    totals[item["type"]] += 1

    if item["type"] == "no_answer":
        passed = len(returned) == 0                                         # off-topic: should find nothing
    else:
        passed = any(ka in item["expected"] for ka in returned)             # any correct article in the top K

    if passed:
        hits[item["type"]] += 1
    else:
        misses.append((item, [r["title"] + " (" + ka + ")" for r, ka in zip(results, returned)]))

# ---- Scores ----
answerable = [t for t in totals if t != "no_answer"]
n_ans, h_ans = sum(totals[t] for t in answerable), sum(hits[t] for t in answerable)
print(f"RECALL@{TOP_K}: {h_ans}/{n_ans} = {h_ans / n_ans:.0%}")
for t in sorted(answerable):
    print(f"  {t:12s} {hits[t]}/{totals[t]}")
if totals["no_answer"]:
    print(f"NO-ANSWER correctly empty: {hits['no_answer']}/{totals['no_answer']}")

# ---- Misses: what came back instead (read these to learn WHY search failed) ----
print("\nMISSES:")
for item, got in misses:
    print(f"- [{item['type']}] {item['question']}   expected {item['expected'] or 'nothing'}")
    for g in got or ["(nothing returned)"]:
        print(f"      got: {g}")
