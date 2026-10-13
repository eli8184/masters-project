import csv
import os
from pathlib import Path
import deepeval
from datasets import load_dataset
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

from readingCompJudge import JUDGE_MODEL, JUDGE_OPTIONS, build_faithfulness_alternatives
from readingCompTestScript import DATASET_NAME, DATASET_SPLIT

# Scores the hand-graded validation answers with both faithfulness alternatives, so they can be
# compared with the hand grades before choosing one for the full run.
KEY_FILE = Path("validation/judge_check_pilot_key.csv").resolve()
OUT_FILE = Path("validation/faithfulness_check_scores.csv").resolve()

if __name__ == "__main__":
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

    answers = list(csv.DictReader(open(KEY_FILE, encoding="utf-8")))
    dataset = {row["question_id"]: row for row in load_dataset(DATASET_NAME, split=DATASET_SPLIT)}

    judge = OllamaModel(
        model=JUDGE_MODEL,
        base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        temperature=0,
        generation_kwargs=JUDGE_OPTIONS,
    )
    metrics = build_faithfulness_alternatives(judge)
    print(f"Judge: {JUDGE_MODEL}, deepeval {deepeval.__version__}, {len(answers)} answers")

    fields = ["answer_id"] + [f for name in metrics for f in (name, f"{name}_reason")]
    with open(OUT_FILE, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        for answer in answers:
            item = dataset[answer["question_id"]]
            test_case = LLMTestCase(
                input=item["question"],
                actual_output=answer["actual_output"],
                retrieval_context=[item["document_extracted"]],
            )
            row = {"answer_id": answer["answer_id"]}
            for name, metric in metrics.items():
                try:
                    metric.measure(test_case)
                    row[name] = round(metric.score, 3)
                    row[f"{name}_reason"] = metric.reason
                except Exception as e:
                    row[name] = ""
                    row[f"{name}_reason"] = f"judge error: {e}"
            print(f"[{answer['answer_id']}] lenient {row['faithfulness_lenient']}, groundedness {row['groundedness']}")
            writer.writerow(row)
            csv_file.flush()

    print(f"Scores written to: {OUT_FILE}")
