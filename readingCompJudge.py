import csv
import os
import re
import string
import sys
from collections import Counter
from pathlib import Path
import deepeval
from datasets import load_dataset
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

from readingCompTestScript import DATASET_NAME, DATASET_SPLIT, NOT_FOUND_ANSWER, RESULTS_DIR, is_refusal, refusal_kind

# Uncompressed flagship judge, as specified in the proposal. Override with READCOMP_JUDGE_MODEL
# (e.g. a small local model) only to smoke-test the pipeline, never for reported results.
JUDGE_MODEL = os.environ.get("READCOMP_JUDGE_MODEL", "llama3.3:70b-instruct-fp16")
# Greedy decoding so the same answer always gets the same score. Ollama's default context
# window (2048 tokens) is too small for a ~1,000-word document plus deepeval's prompt.
JUDGE_OPTIONS = {"seed": 0, "num_ctx": 8192}

# Fixed grading steps for Correctness. Without them, GEval asks the judge to write its own steps
# from the criteria on every run, so two runs could grade by different rules.
CORRECTNESS_STEPS = [
    "Identify the key facts in the expected output, which is the ground-truth answer to the input question.",
    "Check whether the actual output states each key fact correctly. Paraphrases are acceptable.",
    "Extra details in the actual output are acceptable as long as they do not contradict the expected output.",
    "Penalize key facts that are missing from the actual output or contradicted by it.",
]

# Fixed grading steps for the groundedness alternative to FaithfulnessMetric. The judge reads the
# full document, instead of a fact list it first extracts from it (which can miss details and
# make true claims look unsupported).
GROUNDEDNESS_STEPS = [
    "Break the actual output into its individual factual claims.",
    "For each claim, search the retrieval context, which is the full source document, for a sentence that states it or directly implies it.",
    "A claim is supported only if such a sentence exists. Claims that add outcomes, numbers, causes or other details the document does not state are unsupported.",
    "Do not penalize paraphrasing, or claims that only restate the input question.",
    "Do not penalize the actual output for leaving out information from the document. Judge only whether what it does say is supported.",
    "Score by the share of claims that are supported. A claim that contradicts the document should lower the score more than a claim the document simply does not mention.",
]

METRIC_NAMES = ("correctness", "faithfulness", "groundedness", "answer_relevancy")
# READCOMP_METRICS=correctness,... runs only those metrics (the 10 sampled variance runs judge
# correctness only, since the claim-based metrics take several judge calls per answer).
# Metrics left out are blank, with reason "not run".
ACTIVE_METRICS = [m for m in os.environ.get("READCOMP_METRICS", ",".join(METRIC_NAMES)).split(",") if m]
if set(ACTIVE_METRICS) - set(METRIC_NAMES):
    sys.exit(f"Unknown READCOMP_METRICS: {set(ACTIVE_METRICS) - set(METRIC_NAMES)}")

SCORE_FIELDS = [
    "reference_answer",
    "answerable",
    "refused",
    "answer_behavior",
    "token_f1",
    "token_recall",
    "correctness",
    "correctness_reason",
    "faithfulness",
    "faithfulness_reason",
    "groundedness",
    "groundedness_reason",
    "answer_relevancy",
    "answer_relevancy_reason",
]


def build_groundedness(judge):
    # Full-document check that every claim is supported. Reported alongside strict faithfulness:
    # on the hand-graded pilot it agreed with the hand grades 11/14 vs 7/14 for strict faithfulness
    # (validation/judge_check_pilot.xlsx)
    return GEval(
        name="Groundedness",
        model=judge,
        evaluation_steps=GROUNDEDNESS_STEPS,
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT],
        async_mode=False,
    )


def build_metrics(judge):
    # async_mode=False runs the judge calls one at a time, so results don't depend on scheduling
    correctness = GEval(
        name="Correctness",
        model=judge,
        evaluation_steps=CORRECTNESS_STEPS,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        async_mode=False,
    )
    # Only clear "yes" claims count as supported; "borderline" claims fail, so the metric
    # catches vague or partly invented content
    faithfulness = FaithfulnessMetric(model=judge, penalize_ambiguous_claims=True, async_mode=False)
    answer_relevancy = AnswerRelevancyMetric(model=judge, async_mode=False)
    metrics = {
        "correctness": correctness,
        "faithfulness": faithfulness,
        "groundedness": build_groundedness(judge),
        "answer_relevancy": answer_relevancy,
    }
    return {name: metric for name, metric in metrics.items() if name in ACTIVE_METRICS}


def build_faithfulness_alternatives(judge):
    # Candidates to replace the strict FaithfulnessMetric, compared against hand grades
    # (judgeFaithfulnessCheck.py) before the full run
    lenient = FaithfulnessMetric(model=judge, penalize_ambiguous_claims=False, async_mode=False)
    return {"faithfulness_lenient": lenient, "groundedness": build_groundedness(judge)}


def normalize_tokens(text: str) -> list[str]:
    # SQuAD-style normalization: lowercase, drop punctuation and articles, split on whitespace
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return text.split()


def token_overlap(prediction: str, reference: str) -> tuple[float, float]:
    # Returns (F1, recall) of word overlap with the reference answer. F1 suits short answers;
    # for long answers use recall, since a detailed paragraph has low precision by design.
    pred_tokens, ref_tokens = normalize_tokens(prediction), normalize_tokens(reference)
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0, 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall), recall


def answer_behavior(answerable: bool, kind: str) -> str:
    # kind is refusal_kind() of the answer. On an unanswerable question, a hedged answer (says the
    # document lacks the answer, then answers anyway) is reported apart from a made-up answer, but
    # neither is a refusal, so both score 0.
    refused = kind in ("exact", "reworded")
    if answerable:
        return "wrong_refusal" if refused else "answered"
    if refused:
        return "correct_refusal"
    return "hedged_refusal" if kind == "hedged" else "hallucinated"


def score_row(row, reference: str, document: str, metrics) -> dict:
    answerable = reference != NOT_FOUND_ANSWER
    kind = refusal_kind(row["actual_output"])
    refused = is_refusal(row["actual_output"])
    behavior = answer_behavior(answerable, kind)
    scores = {
        "reference_answer": reference,
        "answerable": answerable,
        "refused": refused,
        "answer_behavior": behavior,
    }

    if behavior != "answered":
        # Refusals and answers to unanswerable questions are graded exactly, without the judge:
        # only a correct refusal is right. Faithfulness, groundedness and relevancy break an answer
        # into claims, so they are meaningless for a refusal and are left blank.
        right = 1.0 if behavior == "correct_refusal" else 0.0
        scores.update(token_f1=right, token_recall=right, correctness=right)
        scores["correctness_reason"] = f"exact: {behavior}"
        for name in ("faithfulness", "groundedness", "answer_relevancy"):
            scores[name] = ""
            scores[f"{name}_reason"] = f"not scored: {behavior}"
        return scores

    f1, recall = token_overlap(row["actual_output"], reference)
    scores.update(token_f1=round(f1, 3), token_recall=round(recall, 3))

    test_case = LLMTestCase(
        input=row["question"],
        actual_output=row["actual_output"],
        expected_output=reference,
        retrieval_context=[document],
    )
    for name in METRIC_NAMES:
        if name not in metrics:
            scores[name] = ""
            scores[f"{name}_reason"] = "not run"
    for name, metric in metrics.items():
        try:
            metric.measure(test_case)
            scores[name] = round(metric.score, 3)
            scores[f"{name}_reason"] = metric.reason
        except Exception as e:
            # Keep going if the judge returns unparseable output for one metric
            scores[name] = ""
            scores[f"{name}_reason"] = f"judge error: {e}"
    return scores


def load_finished(scores_csv: Path, rows) -> dict:
    # Scores from an earlier, interrupted run, keyed by question_id, so a resubmitted job continues
    # where it stopped. A score is reused only if it was for the same answer and has no judge
    # error, so regenerated answers and failed judge calls are scored again.
    if not scores_csv.exists():
        return {}
    answers = {row["question_id"]: row["actual_output"] for row in rows}
    finished = {}
    for scored in csv.DictReader(open(scores_csv, encoding="utf-8")):
        same_answer = answers.get(scored["question_id"]) == scored["actual_output"]
        # Rescore failed judge calls, and metrics an earlier run skipped that this run includes
        judge_error = any(scored.get(f"{name}_reason", "").startswith(("judge error", "not run")) for name in ACTIVE_METRICS)
        # Only the score columns are reused, so answer files that gained columns (e.g. timings)
        # keep their existing scores
        if same_answer and not judge_error and set(SCORE_FIELDS) <= set(scored):
            finished[scored["question_id"]] = {name: scored[name] for name in SCORE_FIELDS}
    return finished


if __name__ == "__main__":
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

    # Score the answer files named on the command line, or every readcomp_*.csv from the generation step
    answer_files = [Path(p).resolve() for p in sys.argv[1:]] or sorted(
        p for p in RESULTS_DIR.glob("readcomp_*.csv") if not p.name.startswith(("readcomp_scores_", "readcomp_facts_"))
    )

    # References come from the dataset, not the answer CSV, so older answer files that stored a
    # different reference are graded the same way as new ones
    dataset = {row["question_id"]: row for row in load_dataset(DATASET_NAME, split=DATASET_SPLIT)}

    judge = OllamaModel(
        model=JUDGE_MODEL,
        base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        temperature=0,
        generation_kwargs=JUDGE_OPTIONS,
    )
    metrics = build_metrics(judge)
    print(f"Judge: {JUDGE_MODEL}, deepeval {deepeval.__version__}")

    for answer_file in answer_files:
        rows = list(csv.DictReader(open(answer_file, encoding="utf-8")))
        scores_csv = answer_file.with_name(answer_file.name.replace("readcomp_", "readcomp_scores_", 1))
        finished = load_finished(scores_csv, rows)
        print(f"=== Judging {answer_file.name} ({len(rows)} answers, {len(finished)} already scored) ===")
        judge_errors = 0

        with open(scores_csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()) + SCORE_FIELDS)
            writer.writeheader()

            for row in rows:
                if row["question_id"] in finished:
                    writer.writerow({**row, **finished[row["question_id"]]})
                    continue
                item = dataset[row["question_id"]]
                print(f"[{row['item_index']}] {row['task']}: {row['question']}")
                scores = score_row(row, item["answer"], item["document_extracted"], metrics)
                for name in ACTIVE_METRICS:
                    if scores[f"{name}_reason"].startswith("judge error"):
                        judge_errors += 1
                print(
                    f"   {scores['answer_behavior']}, F1 {scores['token_f1']}, correctness {scores['correctness']}, "
                    f"faithfulness {scores['faithfulness']}, groundedness {scores['groundedness']}, "
                    f"relevancy {scores['answer_relevancy']}"
                )

                writer.writerow({**row, **scores})
                csv_file.flush()

        print(f"   Judge errors in {answer_file.name}: {judge_errors} (scored as blank)\n")

    print(f"Scores written to: {RESULTS_DIR}")
