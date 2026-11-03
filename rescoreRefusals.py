import csv
import glob
import json
import sys
from pathlib import Path
from datasets import load_dataset

from readingCompFacts import FACT_FIELDS, KEY_FACTS_FILE, grade_row
from readingCompJudge import SCORE_FIELDS, answer_behavior, score_row
from readingCompTestScript import DATASET_NAME, DATASET_SPLIT, NOT_FOUND_ANSWER, refusal_kind

# Re-labels existing score and fact files with the current refusal rule (refusal_kind), without
# the judge. Only answers to unanswerable questions change label, and their new labels
# (correct_refusal, hedged_refusal) are scored by exact rules, so no judge call is needed.
# Usage: python rescoreRefusals.py [results_dir ...]   (default: results/ and results/sampled/seed_*/)


def rewrite(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    dirs = [Path(d) for d in sys.argv[1:]] or [Path("results"), *sorted(Path("results/sampled").glob("seed_*"))]
    dataset = {row["question_id"]: row for row in load_dataset(DATASET_NAME, split=DATASET_SPLIT)}
    key_facts = json.loads(KEY_FACTS_FILE.read_text(encoding="utf-8"))["facts"]

    for directory in dirs:
        for path in sorted(directory.glob("readcomp_scores_*.csv")) + sorted(directory.glob("readcomp_facts_*.csv")):
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            changed = 0
            for row in rows:
                item = dataset[row["question_id"]]
                behavior = answer_behavior(item["answer"] != NOT_FOUND_ANSWER, refusal_kind(row["actual_output"]))
                if behavior == row["answer_behavior"]:
                    continue
                if behavior == "answered":
                    sys.exit(f"{path} {row['question_id']}: would need the judge ({row['answer_behavior']} -> answered)")
                changed += 1
                if path.name.startswith("readcomp_scores_"):
                    # Non-answered behaviors return before any metric is measured
                    scores = score_row(row, item["answer"], item["document_extracted"], metrics={})
                    row.update({name: scores[name] for name in SCORE_FIELDS})
                elif behavior in ("correct_refusal", "wrong_refusal"):
                    # Refusals are graded exactly, before any judge call
                    grades = grade_row(None, row, item, key_facts.get(row["question_id"], []))
                    row.update({name: grades[name] for name in FACT_FIELDS})
                else:
                    # hallucinated -> hedged_refusal: the judge's claim grades still apply
                    row["answer_behavior"] = behavior
            if changed:
                rewrite(path, rows)
            print(f"{path}: {changed} relabeled")
