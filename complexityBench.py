import argparse
import base64
import csv
import json
import math
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from pathlib import Path

# Re-runs every generated solution on its LiveCodeBench tests and times it, to measure how the
# running time grows with input size (the empirical time complexity). The original harness only
# records pass/fail per test, so this is a separate, CPU-only step: no GPU or Ollama needed.
#
# Timing happens inside the test process (perf_counter around the solution only), so Python
# start-up and the LiveCodeBench imports are not counted. Fast cases are repeated and the
# fastest run is kept, which removes most scheduling noise.
#
# Usage:
#   python complexityBench.py --dataset lcb_subset.jsonl [--set main|hard] [--runs greedy|sampled|all]
# The dataset is LiveCodeBench code_generation_lite release_v5 as jsonl (the problems used here
# are enough). Writes results/complexity/timings_<set>_<run>_<quant>.csv, one row per test case.

QUANTS = ["fp16", "q8_0", "q4_k_m"]
TIMEOUT_SECONDS = 6  # same per-test limit as the benchmark harness (and LiveCodeBench)
REPEAT_BELOW_SECONDS = 0.2  # cases faster than this are re-run, keeping the fastest time
MAX_REPEATS = 5

# Copied from ollamaTestScript.py (LiveCodeBench's standard imports)
LCB_IMPORT_STRING = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\n"
    "from bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\n"
    "from itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\n"
    "from json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\n"
    "import collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\n"
    "import itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"
)

# Runs inside the test process. argv: solution.py, result.json, mode, func_name.
# The imports run first, untimed; then only the generated code (stdio problems) or only the call
# to the target function (LeetCode problems) is timed.
TIMED_RUNNER = r'''
import io, json, sys, time
solution_path, result_path, mode, func_name = sys.argv[1:5]
REPEAT_BELOW, MAX_REPEATS = float(sys.argv[5]), int(sys.argv[6])
raw_input = sys.stdin.read()
real_stdout = sys.stdout
source = open(solution_path, encoding="utf-8").read()
imports, code = source.split("\n# --- generated code ---\n", 1)
times, output, error = [], "", ""

def fresh_namespace():
    namespace = {"__name__": "__main__", "__builtins__": __builtins__}
    exec(compile(imports, "imports", "exec"), namespace)
    return namespace

try:
    compiled = compile(code, "solution.py", "exec")
    while True:
        if mode == "stdio":
            sys.stdin = io.TextIOWrapper(io.BytesIO(raw_input.encode()), encoding="utf-8")
            sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
            namespace = fresh_namespace()  # `from sys import *` picks up the redirected streams
            start = time.perf_counter()
            try:
                exec(compiled, namespace)
            except SystemExit:
                pass
            elapsed = time.perf_counter() - start
            sys.stdout.flush()
            output = sys.stdout.buffer.getvalue().decode("utf-8", "replace")
            sys.stdout = real_stdout
        else:
            # Anything the module prints (e.g. its own test calls) lands before the answer, as in
            # the original harness, where runner.py imports the solution and then prints the result
            sys.stdout = io.StringIO()
            namespace = fresh_namespace()
            exec(compiled, namespace)
            if "Solution" in namespace:
                target = getattr(namespace["Solution"](), func_name)
            else:
                target = namespace[func_name]
            args = [json.loads(line) for line in raw_input.strip().split("\n")]
            start = time.perf_counter()
            value = target(*args)
            elapsed = time.perf_counter() - start
            output = sys.stdout.getvalue() + json.dumps(value)
            sys.stdout = real_stdout
        times.append(elapsed)
        if elapsed >= REPEAT_BELOW or len(times) >= MAX_REPEATS:
            break
except BaseException as exc:
    sys.stdout = real_stdout
    error = f"{type(exc).__name__}: {exc}"[:300]
with open(result_path, "w", encoding="utf-8") as f:
    json.dump({"times": times, "output": output, "error": error}, f)
'''

# Code that could touch files, processes or the network is not executed at all
UNSAFE = re.compile(r"\b(subprocess|shutil|socket|urllib|requests|ctypes|os\.(system|remove|unlink|rmdir|popen|exec|kill)|"
                    r"__import__|open\s*\([^)]*['\"][wa])")


def clean_llm_output(raw_text: str) -> str:
    # Same as ollamaTestScript.clean_llm_output
    text = raw_text.strip()
    if text.startswith("```python"):
        text = text[9:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def outputs_match(actual: str, expected: str, func_name: str) -> bool:
    # Same as ollamaTestScript.outputs_match
    if func_name:
        try:
            return json.loads(actual) == json.loads(expected)
        except Exception:
            return actual.strip() == expected.strip()
    actual_lines = [line.strip() for line in actual.strip().split("\n")]
    expected_lines = [line.strip() for line in expected.strip().split("\n")]
    if len(actual_lines) != len(expected_lines):
        return False
    for actual_line, expected_line in zip(actual_lines, expected_lines):
        if actual_line == expected_line:
            continue
        try:
            if [Decimal(t) for t in actual_line.split()] != [Decimal(t) for t in expected_line.split()]:
                return False
        except InvalidOperation:
            return False
    return True


def get_function_name(problem) -> str:
    metadata = problem.get("metadata", {})
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            metadata = {}
    if isinstance(metadata, dict) and "func_name" in metadata:
        return metadata["func_name"]
    match = re.search(r"def (\w+)\(", problem.get("starter_code", "") or "")
    return match.group(1) if match else ""


def load_private_test_cases(problem) -> list:
    raw = problem["private_test_cases"]
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def json_size(value) -> int:
    # Input size of a LeetCode-style argument: lists and strings count their elements, scalars count 1
    if isinstance(value, str):
        return max(1, len(value))
    if isinstance(value, list):
        return max(1, sum(json_size(v) for v in value))
    if isinstance(value, dict):
        return max(1, sum(json_size(v) for v in value.values()))
    return 1


def input_size(raw_input: str, func_name: str) -> tuple[int, float]:
    # Returns (n, log10 of the largest number). n counts numbers as 1 and words by their length,
    # so "N=200000 values" and "a string of 200000 letters" both give n = 200000. The largest
    # number matters for problems whose input is one big value (e.g. N up to 10^18).
    numbers = [abs(float(t)) for t in re.findall(r"-?\d+(?:\.\d+)?", raw_input[:2_000_000])]
    max_value = math.log10(max(numbers) + 1) if numbers else 0.0
    if func_name:
        try:
            return sum(json_size(json.loads(line)) for line in raw_input.strip().split("\n")), max_value
        except Exception:
            pass
    n = sum(1 if re.fullmatch(r"-?\d+(?:\.\d+)?", t) else len(t) for t in raw_input.split())
    return max(1, n), max_value


def run_case(workdir: Path, mode: str, func_name: str, raw_input: str) -> dict:
    result_path = workdir / f"result_{abs(hash(raw_input[:200])) % 10**9}_{id(raw_input)}.json"
    try:
        subprocess.run(
            [sys.executable, "-I", str(workdir / "timed_runner.py"), str(workdir / "solution.py"), str(result_path),
             mode, func_name or "", str(REPEAT_BELOW_SECONDS), str(MAX_REPEATS)],
            input=raw_input, capture_output=True, text=True, cwd=str(workdir),
            # The first run gets the full limit; repeats only happen for cases under 0.2 s
            timeout=TIMEOUT_SECONDS + REPEAT_BELOW_SECONDS * MAX_REPEATS + 2,
        )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result_path.unlink()
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "seconds": TIMEOUT_SECONDS, "output": ""}
    except Exception as exc:  # crashed hard (e.g. recursion overflow killed the interpreter)
        return {"status": "runtime_error", "seconds": "", "output": "", "error": str(exc)[:200]}
    if result["error"]:
        return {"status": "runtime_error", "seconds": min(result["times"]) if result["times"] else "",
                "output": "", "error": result["error"]}
    best = min(result["times"])
    if best > TIMEOUT_SECONDS:
        return {"status": "timeout", "seconds": best, "output": result["output"]}
    return {"status": "ok", "seconds": best, "output": result["output"], "repeats": len(result["times"])}


def bench_solution(task: dict, sandbox: Path) -> list[dict]:
    problem, row = task["problem"], task["row"]
    func_name = get_function_name(problem)
    mode = "function" if func_name else "stdio"
    code = clean_llm_output(row["raw_response"])
    base = {"run": task["run"], "quant": task["quant"], "question_id": problem["question_id"],
            "question_title": problem["question_title"], "difficulty": problem["difficulty"], "mode": mode}
    if UNSAFE.search(code):
        return [{**base, "case": "", "status": "skipped_unsafe"}]
    workdir = Path(tempfile.mkdtemp(dir=sandbox))
    (workdir / "solution.py").write_text(LCB_IMPORT_STRING + "\n# --- generated code ---\n" + code, encoding="utf-8")
    (workdir / "timed_runner.py").write_text(TIMED_RUNNER, encoding="utf-8")
    cases = [("public", c) for c in json.loads(problem["public_test_cases"])] + \
            [("private", c) for c in load_private_test_cases(problem)]
    rows = []
    for i, (kind, case) in enumerate(cases):
        n, max_value = input_size(case["input"], func_name)
        result = run_case(workdir, mode, func_name, case["input"])
        status = result["status"]
        if status == "ok":
            status = "passed" if outputs_match(result["output"], str(case["output"]), func_name) else "wrong_answer"
        rows.append({**base, "case": i + 1, "kind": kind, "input_n": n, "input_max_log10": round(max_value, 2),
                     "status": status, "seconds": result["seconds"], "repeats": result.get("repeats", 1),
                     "error": result.get("error", "")})
    return rows


FIELDS = ["run", "quant", "question_id", "question_title", "difficulty", "mode", "case", "kind", "input_n",
          "input_max_log10", "status", "seconds", "repeats", "error"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="LiveCodeBench release_v5 jsonl (at least our problems)")
    parser.add_argument("--set", default="main", choices=["main", "hard"])
    parser.add_argument("--runs", default="greedy", choices=["greedy", "sampled", "all"])
    parser.add_argument("--results", default="results")
    parser.add_argument("--workers", type=int, default=3,
                        help="parallel solutions; keep below the number of performance cores for stable timings")
    args = parser.parse_args()

    results_dir = Path(args.results).resolve()
    out_dir = results_dir / "complexity"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = {}
    with open(args.dataset, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            problems[p["question_id"]] = p

    prefix = "codegen_hard_" if args.set == "hard" else "codegen_"
    sources = []
    if args.runs in ("greedy", "all"):
        sources.append(("greedy", results_dir))
    if args.runs in ("sampled", "all"):
        sources += [(d.name, d) for d in sorted((results_dir / "sampled").glob("seed_*"), key=lambda d: int(d.name[5:]))]

    csv.field_size_limit(10**9)
    with tempfile.TemporaryDirectory(prefix="complexity_sandbox_") as sandbox:
        for run, directory in sources:
            for quant in QUANTS:
                path = directory / f"{prefix}llama3.1_8b_instruct_{quant}.csv"
                out_path = out_dir / f"timings_{args.set}_{run}_{quant}.csv"
                if not path.exists() or out_path.exists():
                    continue  # finished earlier (delete the file to re-run)
                rows = list(csv.DictReader(open(path, encoding="utf-8")))
                tasks = [{"problem": problems[r["question_id"]], "row": r, "run": run, "quant": quant}
                         for r in rows if r["question_id"] in problems]
                missing = len(rows) - len(tasks)
                print(f"{run} {quant}: timing {len(tasks)} solutions" + (f" ({missing} missing from dataset)" if missing else ""),
                      flush=True)
                with ThreadPoolExecutor(args.workers) as pool:
                    results = list(pool.map(lambda t: bench_solution(t, Path(sandbox)), tasks))
                tmp_path = out_path.with_suffix(".partial")
                with open(tmp_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    writer.writeheader()
                    for solution_rows in results:
                        writer.writerows(solution_rows)
                tmp_path.rename(out_path)  # only complete files get the .csv name
                print(f"  wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
