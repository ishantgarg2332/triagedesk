import json
import sys
from pathlib import Path
from triagedesk.rag import find_articles
from triagedesk.draft import draft_reply

cases = json.loads(Path("evals/cases.json").read_text(encoding="utf-8"))

hits, total = 0, 0
for case in cases:
    if case["article"] is None:
        continue
    articles = find_articles(case["ticket"])
    total += 1
    if articles[0]["id"] == case["article"]:
        hits += 1
    print(f"Ticket: {case['ticket']}\nExpected: {case['article']}\nGot: {articles[0]['id']}\n---")

answered_ok, answered_total = 0, 0
flagged_ok, flagged_total = 0, 0
errors = 0

for case in cases:
    try:
        result = draft_reply(case["ticket"])
    except Exception as e:
        errors += 1
        print(f"ERROR: {case['ticket']} ({type(e).__name__})")
        continue

    if case["answered"] is not None:
        answered_total += 1
        if result.answered == case["answered"]:
            answered_ok += 1
        else:
            print(f"ANSWERED WRONG: {case['ticket']}\nReply: {result.reply}\n---")

    if case["flagged"] is not None:
        flagged_total += 1
        if result.flagged == case["flagged"]:
            flagged_ok += 1
        else:
            print(f"Ticket: {case['ticket']}\nExpected: {case['flagged']}\nGot: {result.flagged}\n---")

print(f"Search hit rate: {hits}/{total}")
print(f"Answered correct: {answered_ok}/{answered_total}")
print(f"Flagged correct:  {flagged_ok}/{flagged_total}")
print(f"Errors: {errors}")


if hits != total or answered_ok != answered_total or flagged_ok != flagged_total or errors != 0:
    sys.exit("Evals Failed!")
