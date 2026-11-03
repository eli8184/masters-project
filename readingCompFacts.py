import csv
import json
import os
import sys
from pathlib import Path
import ollama
from datasets import load_dataset

from readingCompJudge import JUDGE_MODEL, JUDGE_OPTIONS, answer_behavior
from readingCompTestScript import DATASET_NAME, DATASET_SPLIT, NOT_FOUND_ANSWER, RESULTS_DIR, refusal_kind

# Fact-level grading, run after readingCompJudge.py:
#   accuracy:  X of Y, where Y are the key facts a fully correct answer must state
#   soundness: share of the answer's own claims that the document supports, with every incorrect
#              or unsupported claim logged
# The key facts are extracted once per question and saved, so every quantization is graded
# against the same Y facts.
KEY_FACTS_FILE = Path("benchmark/readcomp_key_facts.json").resolve()
# Greedy decoding, like the deepeval metrics
OPTIONS = {**JUDGE_OPTIONS, "temperature": 0}

FACT_FIELDS = [
    "reference_answer",
    "answer_behavior",
    "key_facts_total",
    "key_facts_correct",
    "key_facts_missing",
    "key_facts_incorrect",
    "fact_accuracy",
    "fact_verdicts",
    "claims_total",
    "claims_correct",
    "claims_incorrect",
    "claims_unsupported",
    "soundness",
    "wrong_claims",
    "facts_error",
]

KEY_FACTS_SCHEMA = {
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {"type": "string"}}},
    "required": ["facts"],
}

GRADING_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["correct", "missing", "incorrect"]},
                },
                "required": ["index", "verdict"],
            },
        },
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["correct", "incorrect", "unsupported"]},
                },
                "required": ["claim", "verdict"],
            },
        },
    },
    "required": ["facts", "claims"],
}


def ask_judge(client, prompt: str, schema: dict) -> dict:
    # One retry, since a long structured answer can occasionally come back malformed
    for attempt in range(2):
        response = client.chat(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            options=OPTIONS,
            keep_alive=-1,
        )
        try:
            return json.loads(response.message.content)
        except json.JSONDecodeError:
            if attempt == 1:
                raise


def key_facts_prompt(question: str, reference: str) -> str:
    return (
        "Split the reference answer below into the key facts a fully correct answer to the question must state.\n"
        "- Each fact is one short, self-contained sentence.\n"
        "- Include only information that answers the question. Leave out anything the question itself already says.\n"
        "- Use only information in the reference answer. Do not add, infer or repeat facts.\n"
        "- A reference answer with a single fact gives a list of one.\n\n"
        "Example:\n"
        "Question: What did the mayor announce at the March town hall, according to the report?\n"
        "Reference answer: At the March town hall, the mayor announced a new bike lane on Main Street funded by a state grant.\n"
        'Key facts: {"facts": ["The mayor announced a new bike lane on Main Street.", "The bike lane is funded by a state grant."]}\n'
        "(The town hall and its month are in the question, so they are not key facts.)\n\n"
        f"Question: {question}\n"
        f"Reference answer: {reference}\n\n"
        'Return JSON: {"facts": ["...", "..."]}'
    )


def grading_prompt(question: str, document: str, facts: list[str], answer: str) -> str:
    numbered = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts)) or "(none: the question is not answerable from the document)"
    return (
        "You are grading an answer to a reading comprehension question about the document below.\n\n"
        f"Document:\n{document}\n\n"
        f"Question: {question}\n\n"
        f"Key facts a fully correct answer must state:\n{numbered}\n\n"
        f"Answer to grade:\n{answer}\n\n"
        "Task 1. For each key fact, give its index and a verdict:\n"
        '- "correct": the answer states it (paraphrases are fine)\n'
        '- "incorrect": the answer contradicts it\n'
        '- "missing": the answer does not state it\n'
        "Task 2. Break the answer into its individual factual claims and judge each against the document:\n"
        '- "correct": the document states it or directly implies it\n'
        '- "incorrect": the document contradicts it\n'
        '- "unsupported": the document does not state it\n'
        "Do not count restatements of the question as claims.\n\n"
        'Return JSON: {"facts": [{"index": 0, "verdict": "..."}], "claims": [{"claim": "...", "verdict": "..."}]}'
    )


def load_key_facts(client, items: dict) -> dict:
    # Extracts the key facts for every answerable question once, then reuses the saved file
    saved = json.loads(KEY_FACTS_FILE.read_text(encoding="utf-8")) if KEY_FACTS_FILE.exists() else {}
    if saved.get("judge_model") != JUDGE_MODEL:
        saved = {"judge_model": JUDGE_MODEL, "facts": {}}
    for question_id, item in items.items():
        if item["answer"] == NOT_FOUND_ANSWER or question_id in saved["facts"]:
            continue
        facts = ask_judge(client, key_facts_prompt(item["question"], item["answer"]), KEY_FACTS_SCHEMA)["facts"]
        saved["facts"][question_id] = [fact.strip() for fact in facts if fact.strip()]
        print(f"Key facts for {question_id}: {saved['facts'][question_id]}")
        KEY_FACTS_FILE.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return saved["facts"]


def grade_row(client, row, item, facts: list[str]) -> dict:
    reference = item["answer"]
    answerable = reference != NOT_FOUND_ANSWER
    behavior = answer_behavior(answerable, refusal_kind(row["actual_output"]))
    result = dict.fromkeys(FACT_FIELDS, "")
    result.update(reference_answer=reference, answer_behavior=behavior, key_facts_total=len(facts))

    if behavior in ("wrong_refusal", "correct_refusal"):
        # A refusal states no facts and makes no claims, so it is graded exactly: right only if
        # the question is unanswerable. Soundness is left blank.
        right = behavior == "correct_refusal"
        result.update(key_facts_correct=0, key_facts_missing=len(facts), key_facts_incorrect=0,
                      fact_accuracy=1.0 if right else 0.0)
        return result

    try:
        graded = ask_judge(client, grading_prompt(row["question"], item["document_extracted"], facts, row["actual_output"]), GRADING_SCHEMA)
    except Exception as e:
        result["facts_error"] = f"judge error: {e}"
        return result

    # One verdict per key fact; a fact the judge skipped counts as missing
    verdicts = {v["index"]: v["verdict"] for v in graded["facts"] if 0 <= v["index"] < len(facts)}
    fact_verdicts = [{"fact": fact, "verdict": verdicts.get(i, "missing")} for i, fact in enumerate(facts)]
    counts = {name: sum(v["verdict"] == name for v in fact_verdicts) for name in ("correct", "missing", "incorrect")}
    result.update(
        key_facts_correct=counts["correct"],
        key_facts_missing=counts["missing"],
        key_facts_incorrect=counts["incorrect"],
        # An answer to an unanswerable question has no facts to get right: it should have refused
        fact_accuracy=round(counts["correct"] / len(facts), 3) if facts else 0.0,
        fact_verdicts=json.dumps(fact_verdicts),
    )

    claims = graded["claims"]
    claim_counts = {name: sum(c["verdict"] == name for c in claims) for name in ("correct", "incorrect", "unsupported")}
    result.update(
        claims_total=len(claims),
        claims_correct=claim_counts["correct"],
        claims_incorrect=claim_counts["incorrect"],
        claims_unsupported=claim_counts["unsupported"],
        soundness=round(claim_counts["correct"] / len(claims), 3) if claims else "",
        wrong_claims=json.dumps([c for c in claims if c["verdict"] != "correct"]),
    )
    return result


def load_finished(facts_csv: Path, rows) -> dict:
    # Grades from an earlier, interrupted run for the same answers, so a resubmitted job continues
    if not facts_csv.exists():
        return {}
    answers = {row["question_id"]: row["actual_output"] for row in rows}
    finished = {}
    for graded in csv.DictReader(open(facts_csv, encoding="utf-8")):
        if answers.get(graded["question_id"]) == graded["actual_output"] and not graded.get("facts_error") \
                and set(FACT_FIELDS) <= set(graded):
            finished[graded["question_id"]] = {name: graded[name] for name in FACT_FIELDS}
    return finished


if __name__ == "__main__":
    # Grade the answer files named on the command line, or every readcomp_*.csv from the generation step
    answer_files = [Path(p).resolve() for p in sys.argv[1:]] or sorted(
        p for p in RESULTS_DIR.glob("readcomp_*.csv")
        if not p.name.startswith(("readcomp_scores_", "readcomp_facts_"))
    )
    dataset = {row["question_id"]: row for row in load_dataset(DATASET_NAME, split=DATASET_SPLIT)}
    client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    print(f"Fact judge: {JUDGE_MODEL}")

    all_rows = {path: list(csv.DictReader(open(path, encoding="utf-8"))) for path in answer_files}
    question_ids = {row["question_id"] for rows in all_rows.values() for row in rows}
    key_facts = load_key_facts(client, {qid: dataset[qid] for qid in sorted(question_ids)})

    for answer_file, rows in all_rows.items():
        facts_csv = answer_file.with_name(answer_file.name.replace("readcomp_", "readcomp_facts_", 1))
        finished = load_finished(facts_csv, rows)
        print(f"=== Fact grading {answer_file.name} ({len(rows)} answers, {len(finished)} already graded) ===")
        errors = 0
        with open(facts_csv, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()) + FACT_FIELDS)
            writer.writeheader()
            for row in rows:
                qid = row["question_id"]
                result = finished.get(qid) or grade_row(client, row, dataset[qid], key_facts.get(qid, []))
                errors += bool(result["facts_error"])
                print(
                    f"[{row['item_index']}] {result['answer_behavior']}: facts {result['key_facts_correct']}/"
                    f"{result['key_facts_total']}, soundness {result['soundness']} "
                    f"({result['claims_incorrect'] or 0} incorrect, {result['claims_unsupported'] or 0} unsupported claims)"
                )
                writer.writerow({**row, **result})
                csv_file.flush()
        print(f"   Judge errors in {answer_file.name}: {errors} (left blank)\n")

    print(f"Fact grades written to: {RESULTS_DIR}")
