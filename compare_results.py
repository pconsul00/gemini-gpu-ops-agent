"""
Compare evaluation results across models
========================================
Reads eval_results.csv (written by eval_agent.py) and prints a Markdown table:
score per question and overall (mean across runs), worst run, and average latency.
Also writes the table to results.md for the README.

Usage:
  python compare_results.py
  python compare_results.py --models llama3.2:3b ops-llama32-lora ops-llama32-qlora
"""

import argparse
import csv
import statistics
from collections import defaultdict

QUESTIONS = ["Health summary", "Hot GPUs / power", "Pending / scavenger", "Node-04 safe?"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", default="eval_results.csv")
    p.add_argument("--models", nargs="*", help="models to include, in this order (default: all)")
    args = p.parse_args()

    checks = defaultdict(list)        # (model, eval_id, run, q) -> [passed]
    latency = {}                      # (model, eval_id, run, q) -> seconds
    for r in csv.DictReader(open(args.file)):
        k = (r["model"], r["eval_id"], r["run"], int(r["question"]))
        checks[k].append(r["passed"] == "True")
        latency[k] = float(r.get("latency_s") or 0)

    per_model = defaultdict(lambda: defaultdict(list))   # model -> q -> [score per run]
    run_scores = defaultdict(lambda: defaultdict(list))  # model -> (eval_id, run) -> [q scores]
    lat = defaultdict(list)
    for (model, eid, run, q), passed in checks.items():
        s = sum(passed) / len(passed)
        per_model[model][q].append(s)
        run_scores[model][(eid, run)].append(s)
        lat[model].append(latency[(model, eid, run, q)])

    models = args.models or list(per_model)
    header = "| Model | " + " | ".join(QUESTIONS) + " | Overall | Worst run | Runs | Avg s/question |"
    lines = [header, "|" + "---|" * (len(QUESTIONS) + 5)]
    for m in models:
        if m not in per_model:
            print(f"(no results for {m})")
            continue
        qs = [statistics.mean(per_model[m][q]) if per_model[m][q] else float("nan") for q in range(1, 5)]
        runs = [statistics.mean(v) for v in run_scores[m].values() if len(v) == 4]
        # Questions re-run separately (eval_agent.py --questions) count per question above,
        # but only runs with all 4 questions count toward "Worst run".
        overall = statistics.mean(qs)
        worst = min(runs) if runs else float("nan")
        lines.append(f"| {m} | " + " | ".join(f"{x:.0%}" for x in qs) +
                     f" | **{overall:.0%}** | {'n/a' if not runs else f'{worst:.0%}'} | {len(runs)} | {statistics.mean(lat[m]):.1f} |")
    table = "\n".join(lines)
    print(table)
    with open("results.md", "w") as f:
        f.write(table + "\n")
    print("\nSaved to results.md")


if __name__ == "__main__":
    main()
