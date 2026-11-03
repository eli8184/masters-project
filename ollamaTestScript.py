import ast
import base64
import csv
import json
import os
import pickle
import random
import subprocess
import zlib
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from datasets import load_dataset
import ollama

from ollamaTiming import TIMING_FIELDS, generate_with_retry, timing_fields
from samplingConfig import SAMPLING_SEED, apply_sampling

# --- Problem selection ---
# Only problems published after Llama 3.1's December 2023 training cutoff
CUTOFF_DATE = "2024-01-01"
NUM_PROBLEMS = 75
# Fraction drawn from "easy"; the rest come from "medium". Hard problems are excluded because
# the 8B model solves almost none of them, so they cannot show a difference between quantizations.
EASY_FRACTION = 0.75
SELECTION_SEED = 42
# The frozen problem list (part of the benchmark dataset deliverable)
SELECTION_FILE = Path("benchmark/codegen_problems.json").resolve()
# Results file prefix, so the hard set below never mixes with the main set
RESULTS_PREFIX = "codegen_"

# CODEGEN_SET=hard runs a separate set of hard problems instead, reported on its own to show how
# the 8B model does on them (the main set leaves them out, see above).
PROBLEM_SET = os.environ.get("CODEGEN_SET", "main")
if PROBLEM_SET == "hard":
    NUM_PROBLEMS = 25
    EASY_FRACTION = None
    SELECTION_FILE = Path("benchmark/codegen_problems_hard.json").resolve()
    RESULTS_PREFIX = "codegen_hard_"
elif PROBLEM_SET != "main":
    sys.exit(f"Unknown CODEGEN_SET {PROBLEM_SET!r}: use main or hard")


def select_problems(dataset) -> list[dict]:
    # Picks problems by date and difficulty label only, never by model results, so the
    # selection cannot be biased toward or against any quantization level.
    config = {
        "dataset": "livecodebench/code_generation_lite release_v5",
        "cutoff_date": CUTOFF_DATE,
        "num_problems": NUM_PROBLEMS,
        "easy_fraction": EASY_FRACTION,
        "seed": SELECTION_SEED,
    }
    if PROBLEM_SET == "hard":
        config = {**config, "difficulty": "hard"}
        del config["easy_fraction"]

    # Reuse the saved selection so every model is evaluated on exactly the same problems
    if SELECTION_FILE.exists():
        saved = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
        if saved["config"] == config:
            wanted_ids = [p["question_id"] for p in saved["problems"]]
            by_id = {p["question_id"]: p for p in dataset}
            return [by_id[qid] for qid in wanted_ids]
        print(f"Selection settings changed; re-selecting problems and overwriting {SELECTION_FILE}")

    candidates = [p for p in dataset if p["contest_date"] >= CUTOFF_DATE]
    # Sort first so the sample depends only on the seed, not on the dataset's row order
    candidates.sort(key=lambda p: p["question_id"])
    easy = [p for p in candidates if p["difficulty"] == "easy"]
    medium = [p for p in candidates if p["difficulty"] == "medium"]

    rng = random.Random(SELECTION_SEED)
    if PROBLEM_SET == "hard":
        selected = rng.sample([p for p in candidates if p["difficulty"] == "hard"], NUM_PROBLEMS)
    else:
        num_easy = round(NUM_PROBLEMS * EASY_FRACTION)
        selected = rng.sample(easy, num_easy) + rng.sample(medium, NUM_PROBLEMS - num_easy)

    SELECTION_FILE.parent.mkdir(exist_ok=True)
    SELECTION_FILE.write_text(
        json.dumps(
            {
                "config": config,
                "problems": [
                    {
                        "question_id": p["question_id"],
                        "question_title": p["question_title"],
                        "platform": p["platform"],
                        "difficulty": p["difficulty"],
                        "contest_date": p["contest_date"],
                    }
                    for p in selected
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return selected


# 1. Fetch our problems from LiveCodeBench
dataset = load_dataset(
    "livecodebench/code_generation_lite",
    version_tag="release_v5",
    trust_remote_code=True,
    split="test",
)
problems_to_test = select_problems(dataset)

# Ollama local configuration
client = ollama.Client()

# The quantization levels under comparison. Models that are not pulled locally are skipped.
MODELS = [
    "llama3.1:8b-instruct-fp16",
    "llama3.1:8b-instruct-q8_0",
    "llama3.1:8b-instruct-q4_K_M",
]

# Identical decoding settings for every model, passed per request instead of via a Modelfile
# num_predict caps the output length. Without it, a model stuck repeating itself generates forever
# (it hung q4_K_M for the whole job). 4096 tokens is several times the longest finished answer.
GENERATION_OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 4096}

# Global base path to store the generated code files for visual inspection
SANDBOX_BASE_DIR = Path("test_sandbox").resolve()
RESULTS_DIR = Path("results").resolve()
GENERATION_OPTIONS, RESULTS_DIR = apply_sampling(GENERATION_OPTIONS, RESULTS_DIR)
if SAMPLING_SEED:
    SANDBOX_BASE_DIR = SANDBOX_BASE_DIR / "sampled" / f"seed_{SAMPLING_SEED}"

# Per-test-case time limit (LiveCodeBench's own harness uses 6 seconds)
TEST_TIMEOUT_SECONDS = 6

# Prepended to every generated solution, copied verbatim from LiveCodeBench's harness
# (lcb_runner/evaluation/testing_util.py), so a missing standard-library import is not
# counted as a failure and scores stay comparable to the LiveCodeBench leaderboard.
LCB_IMPORT_STRING = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\n"
    "from bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\n"
    "from itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\n"
    "from json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\n"
    "import collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\n"
    "import itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"
)

CSV_FIELDS = [
    "model",
    "problem_index",
    "question_id",
    "question_title",
    "platform",
    "difficulty",
    "contest_date",
    "mode",
    "public_passed",
    "public_total",
    "private_passed",
    "private_total",
    "passed",
    "total",
    "pass_rate",
    "all_passed",
    "failures",
] + TIMING_FIELDS + ["raw_response"]

# Runner for LeetCode-style problems. LiveCodeBench stores one JSON-encoded argument per
# line of the input, and the expected output as JSON, so the runner reads the arguments
# from stdin and prints the return value as JSON.
RUNNER_TEMPLATE = """
import sys
import json
import solution

args = [json.loads(line) for line in sys.stdin.read().strip().split("\\n")]

# Instantiate class Solution if the LLM wrapped it inside one
if hasattr(solution, "Solution"):
    target = getattr(solution.Solution(), {func_name!r})
else:
    target = getattr(solution, {func_name!r})

print(json.dumps(target(*args)), end="")
"""


def safe_name(text: str) -> str:
    # Makes a string usable as a Windows folder name (model tags contain ':' and '/').
    for ch in ':/\\ -':
        text = text.replace(ch, "_")
    return text.lower()


def clean_llm_output(raw_text: str) -> str:
    # Strips away backticks and markdown formatting if the LLM ignored our rules.
    text = raw_text.strip()
    if text.startswith("```python"):
        text = text[9:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def get_function_name(problem) -> str:
    # Finds the target function name via metadata or by parsing the starter code template.
    metadata = problem.get("metadata", {})
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            pass
    if isinstance(metadata, dict) and "func_name" in metadata:
        return metadata["func_name"]

    starter_code = problem.get("starter_code", "")
    if starter_code:
        try:
            parsed_ast = ast.parse(starter_code)
            for node in ast.walk(parsed_ast):
                if isinstance(node, ast.FunctionDef):
                    return node.name
        except Exception:
            pass
    return None


def load_private_test_cases(problem) -> list:
    # LiveCodeBench Lite stores private tests as base64 -> zlib -> pickle -> JSON string.
    # Older releases stored them as plain JSON, so try that first.
    raw = problem["private_test_cases"]
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def shorten(text: str, limit: int = 200) -> str:
    # Private test inputs can be megabytes long; keep console output readable.
    text = str(text).strip()
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text)} chars)"


def outputs_match(actual: str, expected: str, func_name: str) -> bool:
    if func_name:
        # Both sides are JSON, so compare parsed values (ignores spacing differences)
        try:
            return json.loads(actual) == json.loads(expected)
        except Exception:
            return actual.strip() == expected.strip()
    # Standard I/O, graded like LiveCodeBench's grade_stdio: compare stripped lines; if a line
    # differs as text, compare its whitespace-separated tokens as numbers (so "1.0" == "1.00")
    actual_lines = [line.strip() for line in actual.strip().split("\n")]
    expected_lines = [line.strip() for line in expected.strip().split("\n")]
    if len(actual_lines) != len(expected_lines):
        return False
    for actual_line, expected_line in zip(actual_lines, expected_lines):
        if actual_line == expected_line:
            continue
        try:
            actual_numbers = [Decimal(token) for token in actual_line.split()]
            expected_numbers = [Decimal(token) for token in expected_line.split()]
        except InvalidOperation:
            return False
        if actual_numbers != expected_numbers:
            return False
    return True


def run_via_visible_files(
    generated_code: str, func_name: str, test_cases: list, problem_folder: Path
) -> tuple[int, int, list[str]]:
    passed = 0
    failures = []

    # Ensure the folder structure exists locally
    problem_folder.mkdir(parents=True, exist_ok=True)
    solution_file = problem_folder / "solution.py"
    runner_file = problem_folder / "runner.py"

    # Write the LLM code to a permanent, viewable file, with LiveCodeBench's standard imports on top
    solution_file.write_text(LCB_IMPORT_STRING + "\n\n" + generated_code, encoding="utf-8")

    if func_name:
        # STRATEGY 1: Problem expects a function return (LeetCode style)
        runner_file.write_text(RUNNER_TEMPLATE.format(func_name=func_name), encoding="utf-8")
        entry_file = "runner.py"
    else:
        # STRATEGY 2: Problem expects standard I/O (AtCoder/Codeforces style)
        entry_file = "solution.py"

    for i, case in enumerate(test_cases):
        raw_input = case["input"]
        expected_output = str(case["output"])

        try:
            process = subprocess.run(
                [sys.executable, entry_file],
                input=raw_input,
                capture_output=True,
                text=True,
                timeout=TEST_TIMEOUT_SECONDS,
                cwd=str(problem_folder),
            )
            actual_output = process.stdout

            if process.returncode != 0:
                failures.append(f"case {i+1}: runtime error")
                print(f"   ↳ Case {i+1} Runtime Crash Error:\n{shorten(process.stderr, 1000)}")
            elif outputs_match(actual_output, expected_output, func_name):
                passed += 1
            else:
                failures.append(f"case {i+1}: wrong answer")
                print(f"   ↳ Case {i+1} Mismatch:")
                print(f"       Input:    {shorten(repr(raw_input))}")
                print(f"       Expected: {shorten(expected_output)}")
                print(f"       Got:      {shorten(actual_output)}")

        except subprocess.TimeoutExpired:
            failures.append(f"case {i+1}: timeout")
            print(f"   ↳ Case {i+1} Timed out (Possible Infinite Loop)")
        except Exception as e:
            failures.append(f"case {i+1}: infrastructure error")
            print(f"   ↳ Case {i+1} Test Infrastructure Error: {e}")

    return passed, len(test_cases), failures


def build_prompt(problem, func_name: str) -> str:
    if func_name:
        prompt_requirements = (
            f"- Your function MUST be named exactly `{func_name}`.\n"
            f"- Do NOT use input() or print(). Return the calculated value directly."
        )
    else:
        prompt_requirements = (
            f"- Read all inputs directly from standard input (e.g., using input() or sys.stdin.read()).\n"
            f"- Print your final answer directly to standard output using print()."
        )

    return (
        f"Task: Write a Python 3 solution to solve the following programming problem.\n\n"
        f"Problem Description:\n{problem['question_content']}\n\n"
        f"Starter Template Code:\n{problem.get('starter_code', '')}\n\n"
        f"Execution Instructions:\n"
        f"{prompt_requirements}\n"
        f"- Return ONLY the final executable Python code block without any conversational filler text."
    )


def load_finished(results_csv: Path) -> list[dict]:
    # Rows from an earlier, interrupted run that match the current problem list, so a resubmitted
    # job continues where it stopped. Rows for other problems (e.g. an older selection) are dropped.
    if not results_csv.exists():
        return []
    expected = {(str(i + 1), p["question_id"]) for i, p in enumerate(problems_to_test)}
    rows = list(csv.DictReader(open(results_csv, encoding="utf-8")))
    return [row for row in rows if (row["problem_index"], row["question_id"]) in expected]


def installed_models() -> set[str]:
    return {m.model for m in client.list().models}


# --- Main Benchmarking Loop ---
# Optionally pick models on the command line, e.g. `python ollamaTestScript.py llama3.1:8b-instruct-q8_0`
requested_models = sys.argv[1:] or MODELS
available = installed_models()
models_to_run = [m for m in requested_models if m in available]
for missing in [m for m in requested_models if m not in available]:
    print(f"Skipping '{missing}': not pulled locally (run `ollama pull {missing}`)")

print(
    f"Starting evaluation on {len(problems_to_test)} LiveCodeBench problems "
    f"x {len(models_to_run)} models...\n"
)

SANDBOX_BASE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for model_name in models_to_run:
    # One CSV per model, so running a single model never overwrites another model's results.
    # Rows are written after every problem so a crash mid-run keeps everything finished so far.
    results_csv = RESULTS_DIR / f"{RESULTS_PREFIX}{safe_name(model_name)}.csv"
    finished = load_finished(results_csv)
    done = {row["question_id"] for row in finished}
    with open(results_csv, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(finished)
        csv_file.flush()
        print(f"=== Model: {model_name} ({len(done)}/{len(problems_to_test)} already tested) ===")
        model_dir = SANDBOX_BASE_DIR / PROBLEM_SET / safe_name(model_name) if PROBLEM_SET != "main" else SANDBOX_BASE_DIR / safe_name(model_name)

        for index, problem in enumerate(problems_to_test):
            if problem["question_id"] in done:
                continue
            func_name = get_function_name(problem)
            mode_str = f"function '{func_name}()'" if func_name else "Standard I/O stream"

            print(
                f"[{index+1}/{len(problems_to_test)}] Testing Problem: "
                f"'{problem['question_title']}' via {mode_str}"
            )

            problem_dir = model_dir / f"problem_{index+1}_{safe_name(problem['question_title'])}"
            problem_dir.mkdir(parents=True, exist_ok=True)

            # Unload the model so every request starts cold. A warm model reuses the cached
            # prompt prefix from the previous problem, which changes the floating-point path
            # and therefore the "deterministic" temperature-0 output.
            client.generate(model=model_name, prompt="", keep_alive=0)
            response = generate_with_retry(
                client,
                model=model_name,
                prompt=build_prompt(problem, func_name),
                options=GENERATION_OPTIONS,
            )
            (problem_dir / "raw_response.txt").write_text(response.response, encoding="utf-8")
            cleaned_code = clean_llm_output(response.response)

            public_cases = json.loads(problem["public_test_cases"])
            private_cases = load_private_test_cases(problem)

            print("   Public tests:")
            public_score, public_total, public_failures = run_via_visible_files(
                cleaned_code, func_name, public_cases, problem_dir
            )
            print("   Private tests:")
            private_score, private_total, private_failures = run_via_visible_files(
                cleaned_code, func_name, private_cases, problem_dir
            )

            score = public_score + private_score
            total = public_total + private_total
            failures = [f"public {f}" for f in public_failures] + [
                f"private {f}" for f in private_failures
            ]

            rate = (score / total) * 100 if total > 0 else 0
            print(
                f" -> Result: {score}/{total} test cases passed ({rate:.1f}%) "
                f"[public {public_score}/{public_total}, private {private_score}/{private_total}]"
            )
            print(f" -> Code saved to: {problem_dir}/\n")

            writer.writerow(
                {
                    "model": model_name,
                    "problem_index": index + 1,
                    "question_id": problem["question_id"],
                    "question_title": problem["question_title"],
                    "platform": problem["platform"],
                    "difficulty": problem["difficulty"],
                    "contest_date": problem["contest_date"],
                    "mode": "function" if func_name else "stdio",
                    "public_passed": public_score,
                    "public_total": public_total,
                    "private_passed": private_score,
                    "private_total": private_total,
                    "passed": score,
                    "total": total,
                    "pass_rate": round(rate, 1),
                    "all_passed": total > 0 and score == total,
                    "failures": "; ".join(failures),
                    **timing_fields(response),
                    "raw_response": response.response,
                }
            )
            csv_file.flush()

print(f"Results written to: {RESULTS_DIR}")
