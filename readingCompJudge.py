import csv
import os
import sys
from pathlib import Path
from datasets import load_dataset
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

from readingCompTestScript import DATASET_NAME, DATASET_SPLIT, RESULTS_DIR

# Uncompressed flagship judge, as specified in the proposal
JUDGE_MODEL = "llama3.3:70b-instruct-fp16"
# Greedy decoding so the same answer always gets the same score. Ollama's default context
# window (2048 tokens) is too small for a ~1,000-word document plus deepeval's prompt.
JUDGE_OPTIONS = {"seed": 0, "num_ctx": 8192}

SCORE_FIELDS = [
    "correctness",
    "correctness_reason",
    "faithfulness",
    "faithfulness_reason",
    "answer_relevancy",
    "answer_relevancy_reason",
]


def build_metrics(judge):
    # async_mode=False runs the judge calls one at a time, so results don't depend on scheduling
    correctness = GEval(
        name="Correctness",
        model=judge,
        criteria=(
            "Determine whether the actual output answers the input question with the same facts "
            "as the expected output (the ground truth). Penalize facts that are missing from or "
            "contradict the expected output. Do not penalize wording, formatting, or extra details "
            "that are consistent with the expected output. If the expected output says the answer "
            "is not found in the document, the actual output is only correct if it also declines "
            "to answer."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        async_mode=False,
    )
    faithfulness = FaithfulnessMetric(model=judge, async_mode=False)
    answer_relevancy = AnswerRelevancyMetric(model=judge, async_mode=False)
    return {
        "correctness": correctness,
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
    }


if __name__ == "__main__":
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

    # Score the answer files named on the command line, or every readcomp_*.csv from the generation step
    answer_files = [Path(p).resolve() for p in sys.argv[1:]] or sorted(
        p for p in RESULTS_DIR.glob("readcomp_*.csv") if not p.name.startswith("readcomp_scores_")
    )

    documents = {row["question_id"]: row["document_extracted"] for row in load_dataset(DATASET_NAME, split=DATASET_SPLIT)}

    judge = OllamaModel(
        model=JUDGE_MODEL,
        base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        temperature=0,
        generation_kwargs=JUDGE_OPTIONS,
    )
    metrics = build_metrics(judge)

    for answer_file in answer_files:
        rows = list(csv.DictReader(open(answer_file, encoding="utf-8")))
        scores_csv = answer_file.with_name(answer_file.name.replace("readcomp_", "readcomp_scores_", 1))
        print(f"=== Judging {answer_file.name} ({len(rows)} answers) ===")

        with open(scores_csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()) + SCORE_FIELDS)
            writer.writeheader()

            for row in rows:
                test_case = LLMTestCase(
                    input=row["question"],
                    actual_output=row["actual_output"],
                    expected_output=row["expected_output"],
                    retrieval_context=[documents[row["question_id"]]],
                )
                print(f"[{row['item_index']}] {row['task']}: {row['question']}")

                scores = {}
                for name, metric in metrics.items():
                    try:
                        metric.measure(test_case)
                        scores[name] = round(metric.score, 3)
                        scores[f"{name}_reason"] = metric.reason
                        print(f"   {name}: {metric.score:.2f}")
                    except Exception as e:
                        # Keep going if the judge returns unparseable output for one metric
                        scores[name] = ""
                        scores[f"{name}_reason"] = f"judge error: {e}"
                        print(f"   {name}: judge error: {e}")

                writer.writerow({**row, **scores})
                csv_file.flush()

    print(f"Scores written to: {RESULTS_DIR}")
