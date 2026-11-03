import csv
import json
import random
import re
import sys
from pathlib import Path
from datasets import load_dataset
import ollama

from ollamaTiming import TIMING_FIELDS, generate_with_retry, timing_fields
from samplingConfig import apply_sampling

# --- Problem selection ---
# RepLiQA's documents are synthetic and non-factual, and repliqa_0 was released in June 2024,
# after Llama 3.1's December 2023 training cutoff, so answers cannot come from memorization.
DATASET_NAME = "ServiceNow/repliqa"
DATASET_SPLIT = "repliqa_0"
# Number of items per task type. "short" asks for one sentence, "long" for a detailed paragraph.
# Both are graded against RepLiQA's concise `answer`: its `long_answer` is a passage copied from
# the document, not a written answer, so it is not a fair reference for either length.
NUM_ITEMS = {"short": 38, "long": 37}
SELECTION_SEED = 42
# The frozen item list (part of the benchmark dataset deliverable)
SELECTION_FILE = Path("benchmark/readcomp_problems.json").resolve()

# RepLiQA marks unanswerable questions with this exact answer. They are kept in the pool on
# purpose: a model that invents an answer instead of saying so is hallucinating.
NOT_FOUND_ANSWER = "The answer is not found in the document."


def select_items(dataset) -> list[dict]:
    # Picks items by seed only, never by model results, and uses each document at most once
    # so no two items share a context.
    config = {
        "dataset": f"{DATASET_NAME} {DATASET_SPLIT}",
        "num_items": NUM_ITEMS,
        "seed": SELECTION_SEED,
    }

    if SELECTION_FILE.exists():
        saved = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
        if saved["config"] == config:
            by_id = {row["question_id"]: row for row in dataset}
            return [{**by_id[item["question_id"]], "task": item["task"]} for item in saved["items"]]
        print(f"Selection settings changed; re-selecting items and overwriting {SELECTION_FILE}")

    # Group questions by document, sorted so the sample depends only on the seed
    by_document = {}
    for row in dataset:
        by_document.setdefault(row["document_id"], []).append(row)
    document_ids = sorted(by_document)

    rng = random.Random(SELECTION_SEED)
    total = sum(NUM_ITEMS.values())
    picked_documents = rng.sample(document_ids, total)

    selected = []
    for task, count in NUM_ITEMS.items():
        for document_id in picked_documents[len(selected):len(selected) + count]:
            questions = sorted(by_document[document_id], key=lambda r: r["question_id"])
            selected.append({**rng.choice(questions), "task": task})

    SELECTION_FILE.parent.mkdir(exist_ok=True)
    SELECTION_FILE.write_text(
        json.dumps(
            {
                "config": config,
                "items": [
                    {
                        "question_id": item["question_id"],
                        "document_id": item["document_id"],
                        "document_topic": item["document_topic"],
                        "task": item["task"],
                        "question": item["question"],
                    }
                    for item in selected
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return selected


def expected_output(item) -> str:
    # The ground-truth facts, for both task lengths (unanswerable questions expect NOT_FOUND_ANSWER)
    return item["answer"]


# A first sentence saying the document does not contain the answer, in the model's own words
# (e.g. "The document does not mention specific measures for ...")
REWORDED_REFUSAL = re.compile(
    r"\b(document|text|article|passage)\b[^.]{0,150}\b(does not|doesn't|did not|is not|isn't)\b[^.]{0,20}"
    r"\b(mention|state|stated|provide|specify|specified|say|contain|include|discuss|address|describe|explain)"
    r"|\bnot (explicitly )?(mentioned|stated|provided|specified|discussed|addressed) in the (document|text)",
    re.IGNORECASE,
)
# A refusal followed by an answer anyway ("..., but it notes ...", "However, it can be inferred ...")
HEDGE = re.compile(r"\b(however|but|although|it can be inferred|this implies|suggest)", re.IGNORECASE)


def refusal_kind(answer: str) -> str:
    # "exact": the instructed reply (matched loosely: case, quotes, punctuation)
    # "reworded": only the first sentence, saying the document does not contain the answer
    # "hedged": says so in the first sentence, then answers anyway
    # "": an answer
    if "answer is not found in the document" in answer.lower():
        return "exact"
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
    if not sentences or not REWORDED_REFUSAL.search(sentences[0]):
        return ""
    if len(sentences) == 1 and not HEDGE.search(sentences[0].split(",", 1)[-1] if "," in sentences[0] else ""):
        return "reworded"
    return "hedged"


def is_refusal(answer: str) -> bool:
    # A clear refusal, in the instructed words or the model's own. Hedged answers count as answers.
    return refusal_kind(answer) in ("exact", "reworded")


# The quantization levels under comparison. Models that are not pulled locally are skipped.
MODELS = [
    "llama3.1:8b-instruct-fp16",
    "llama3.1:8b-instruct-q8_0",
    "llama3.1:8b-instruct-q4_K_M",
]

# Identical decoding settings for every model (same as the code generation benchmark)
# num_predict caps the output length. Without it, a model stuck repeating itself generates forever
# (it hung q4_K_M for the whole job). 4096 tokens is several times the longest finished answer.
GENERATION_OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 4096}

RESULTS_DIR = Path("results").resolve()
GENERATION_OPTIONS, RESULTS_DIR = apply_sampling(GENERATION_OPTIONS, RESULTS_DIR)

CSV_FIELDS = [
    "model",
    "item_index",
    "question_id",
    "document_id",
    "document_topic",
    "task",
    "question",
    "expected_output",
    "actual_output",
] + TIMING_FIELDS

TASK_INSTRUCTIONS = {
    "short": "Answer in one concise sentence.",
    "long": (
        "Answer in a detailed paragraph of 3 to 5 sentences, including the relevant "
        "supporting details from the document."
    ),
}


def build_prompt(item) -> str:
    return (
        f"Read the following document and answer the question using only information from the document.\n\n"
        f"Document:\n{item['document_extracted']}\n\n"
        f"Question: {item['question']}\n\n"
        f"Instructions:\n"
        f"- {TASK_INSTRUCTIONS[item['task']]}\n"
        f"- If the document does not contain the answer, reply exactly: \"{NOT_FOUND_ANSWER}\"\n"
        f"- Return ONLY the answer without any conversational filler text."
    )


def load_finished(results_csv: Path, items) -> list[dict]:
    # Rows from an earlier, interrupted run that match the current item list, so a resubmitted
    # job continues where it stopped. Rows for other items (e.g. an older selection) are dropped.
    if not results_csv.exists():
        return []
    expected = {(str(i + 1), item["question_id"]) for i, item in enumerate(items)}
    rows = list(csv.DictReader(open(results_csv, encoding="utf-8")))
    return [row for row in rows if (row["item_index"], row["question_id"]) in expected]


def safe_name(text: str) -> str:
    # Makes a string usable as a file name (model tags contain ':' and '/').
    for ch in ':/\\ -':
        text = text.replace(ch, "_")
    return text.lower()


if __name__ == "__main__":
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    items = select_items(dataset)

    # Ollama local configuration (reads OLLAMA_HOST if set)
    client = ollama.Client()

    # Optionally pick models on the command line, e.g. `python readingCompTestScript.py llama3.1:8b-instruct-q8_0`
    requested_models = sys.argv[1:] or MODELS
    available = {m.model for m in client.list().models}
    models_to_run = [m for m in requested_models if m in available]
    for missing in [m for m in requested_models if m not in available]:
        print(f"Skipping '{missing}': not pulled locally (run `ollama pull {missing}`)")

    print(f"Generating answers for {len(items)} RepLiQA items x {len(models_to_run)} models...\n")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name in models_to_run:
        # One CSV per model; rows are written after every item so a crash keeps finished work.
        results_csv = RESULTS_DIR / f"readcomp_{safe_name(model_name)}.csv"
        finished = load_finished(results_csv, items)
        done = {row["question_id"] for row in finished}
        with open(results_csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(finished)
            csv_file.flush()
            print(f"=== Model: {model_name} ({len(done)}/{len(items)} already answered) ===")

            for index, item in enumerate(items):
                if item["question_id"] in done:
                    continue
                print(f"[{index+1}/{len(items)}] {item['task']}: {item['question']}")

                # Unload the model so every request starts cold, as in the code benchmark
                client.generate(model=model_name, prompt="", keep_alive=0)
                response = generate_with_retry(
                    client,
                    model=model_name,
                    prompt=build_prompt(item),
                    options=GENERATION_OPTIONS,
                )
                answer = response.response.strip()
                print(f"   -> {answer}\n")

                writer.writerow(
                    {
                        "model": model_name,
                        "item_index": index + 1,
                        "question_id": item["question_id"],
                        "document_id": item["document_id"],
                        "document_topic": item["document_topic"],
                        "task": item["task"],
                        "question": item["question"],
                        "expected_output": expected_output(item),
                        "actual_output": answer,
                        **timing_fields(response),
                    }
                )
                csv_file.flush()

    print(f"Answers written to: {RESULTS_DIR}")
