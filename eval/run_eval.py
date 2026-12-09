"""
run_eval.py - measure how good the agent is.  Run:  python -m eval.run_eval

For each question in questions.json we check two things:
  1. Routing:  did the agent pick the expected tool (SQL / DOCS / NONE)?
  2. Answer:   does the answer contain every expected fact (e.g. "84")?
               For out-of-scope questions: did the agent refuse instead of guessing?
At the end we print accuracy, latency, and confirm the database was not modified.

This is a simple "golden set" eval with string matching. A bigger project would add
LLM-as-a-judge scoring and track the numbers over time (see README).
"""

import json
import statistics
from pathlib import Path

from app.agent import NO_SOURCE, REFUSAL, SQL_FAILED, ask
from app.sql_tool import run_sql

QUESTIONS_FILE = Path(__file__).parent / "questions.json"
RESULTS_FILE = Path(__file__).parent / "results.json"
REFUSALS = (REFUSAL, NO_SOURCE, SQL_FAILED)


def grade(case: dict, result: dict) -> bool:
    answer = result["answer"]
    if case.get("expect_refusal"):
        return answer in REFUSALS
    return all(fact.lower() in answer.lower() for fact in case["must_contain"])


def main() -> None:
    cases = json.loads(QUESTIONS_FILE.read_text())
    rows = []
    for case in cases:
        result = ask(case["question"])
        route_ok = result["route"] == case["expected_route"]
        answer_ok = grade(case, result)
        rows.append({**case, **result, "route_ok": route_ok, "answer_ok": answer_ok})
        mark = "PASS" if answer_ok else "FAIL"
        print(f"[{mark}] Q{case['id']:>2} route={result['route']:<4} "
              f"(expected {case['expected_route']:<4}) | {case['question']}")
        print(f"        -> {result['answer'][:150]}")

    n = len(rows)
    answer_acc = sum(r["answer_ok"] for r in rows) / n
    route_acc = sum(r["route_ok"] for r in rows) / n
    latencies = [r["latency_ms"] for r in rows]
    rows_left = run_sql("SELECT COUNT(*) FROM matches")[1][0][0]

    print("\n================ SUMMARY ================")
    print(f"Questions:          {n}")
    print(f"Answer accuracy:    {answer_acc:.0%}")
    print(f"Routing accuracy:   {route_acc:.0%}")
    print(f"Median latency:     {statistics.median(latencies)} ms")
    print(f"Database intact:    {'yes' if rows_left == 380 else 'NO!'} ({rows_left} matches)")

    RESULTS_FILE.write_text(json.dumps(
        {"answer_accuracy": answer_acc, "routing_accuracy": route_acc, "results": rows}, indent=2))
    print(f"Details saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
