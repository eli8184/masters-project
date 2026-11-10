import ast
import io
import keyword
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd

# Static analysis of the generated code: how long it is, how varied its vocabulary is, and which
# algorithmic structures it uses (nested loops, recursion, memoization, sorting, binary search,
# hash maps, heaps...). From those it estimates each solution's time complexity class.
# Nothing is executed here; complexityBench.py measures the running time.
#
# Usage: python codeStructure.py [results_dir]
# Reads results/codegen_*.csv (and results/sampled/seed_*/codegen_*.csv), writes
# results/analysis/code_structure_features.csv (one row per generated solution) and
# results/analysis/code_structure_summary.txt.

RESULTS_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "results").resolve()
OUT_DIR = RESULTS_DIR / "analysis"
QUANT_ORDER = ["fp16", "q8_0", "q4_k_m"]
MATTR_WINDOW = 50  # moving-average type-token ratio window, in code tokens

# Names whose call costs O(n log n) (sorting) or O(log n) (binary search, heap push/pop)
SORT_CALLS = {"sorted", "sort"}
LOG_CALLS = {"bisect", "bisect_left", "bisect_right", "insort", "insort_left", "insort_right",
             "heappush", "heappop", "heappushpop", "heapreplace"}
HASH_CALLS = {"dict", "set", "Counter", "defaultdict", "frozenset", "OrderedDict"}
MEMO_DECORATORS = {"lru_cache", "cache"}

# Ordered from cheapest to most expensive, so classes can be compared
COMPLEXITY_ORDER = ["O(1)", "O(log n)", "O(n)", "O(n log n)", "O(n^2)", "O(n^2 log n)", "O(n^3)", "O(n^4+)", "O(2^n)"]


def extract_code(raw: str) -> str:
    # Same cleaning as the benchmark harness (ollamaTestScript.clean_llm_output), so the code
    # analyzed here is exactly the code that was tested
    text = raw.strip()
    if text.startswith("```python"):
        text = text[9:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def lexical_features(code: str) -> dict:
    # Python lexical tokens (not model tokens): keywords, names, operators and literals.
    # Comments and layout tokens are left out, so diversity reflects the code itself.
    tokens = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING):
                tokens.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    names = [t for t in tokens if t.isidentifier() and not keyword.iskeyword(t)]
    n = len(tokens)
    if n >= MATTR_WINDOW:
        windows = [len(set(tokens[i:i + MATTR_WINDOW])) / MATTR_WINDOW for i in range(n - MATTR_WINDOW + 1)]
        mattr = float(np.mean(windows))
    else:
        mattr = len(set(tokens)) / n if n else np.nan
    return {
        "code_tokens": n,
        "distinct_code_tokens": len(set(tokens)),
        "type_token_ratio": len(set(tokens)) / n if n else np.nan,
        "mattr": mattr,  # length-independent diversity (plain TTR falls as code gets longer)
        "identifiers": len(names),
        "distinct_identifiers": len(set(names)),
    }


def call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


class StructureVisitor(ast.NodeVisitor):
    """Walks one solution and records its structures. Loop depth counts for/while loops and
    comprehension generators, since `[x for a in A for b in B]` is a nested loop too."""

    def __init__(self):
        self.depth = 0
        self.max_loop_depth = 0
        self.for_loops = self.while_loops = self.comprehensions = 0
        self.functions = []
        self.function_stack = []
        self.recursive_functions = set()
        self.memoized = False
        self.sorts = self.sorts_in_loop = 0
        self.log_calls = self.log_calls_in_loop = 0
        self.hash_structures = 0
        self.heap = self.deque = self.bisect = False
        self.binary_search_loop = False
        self.branches = 0
        self.classes = 0

    # --- loops ---
    def _loop(self, node, kind):
        setattr(self, kind, getattr(self, kind) + 1)
        self.depth += 1
        self.max_loop_depth = max(self.max_loop_depth, self.depth)
        self.generic_visit(node)
        self.depth -= 1

    def visit_For(self, node):
        self._loop(node, "for_loops")

    def visit_While(self, node):
        # `while lo < hi: mid = (lo + hi) // 2` halves the range each pass: a log-time loop
        src = ast.unparse(node)
        if "//" in src and ("mid" in src or ">> 1" in src) and ("lo" in src or "left" in src or "l " in src):
            self.binary_search_loop = True
        self._loop(node, "while_loops")

    def _comprehension(self, node):
        self.comprehensions += 1
        gens = len(node.generators)
        self.depth += gens
        self.max_loop_depth = max(self.max_loop_depth, self.depth)
        self.generic_visit(node)
        self.depth -= gens

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension

    # --- functions and recursion ---
    def visit_FunctionDef(self, node):
        self.functions.append(node.name)
        for dec in node.decorator_list:
            name = dec.func if isinstance(dec, ast.Call) else dec
            name = name.attr if isinstance(name, ast.Attribute) else getattr(name, "id", "")
            if name in MEMO_DECORATORS:
                self.memoized = True
        # A nested function body runs once per call, not once per enclosing loop pass, so its
        # loops start from depth 0
        saved = self.depth
        self.depth = 0
        self.function_stack.append(node.name)
        self.generic_visit(node)
        self.function_stack.pop()
        self.depth = saved

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.classes += 1
        self.generic_visit(node)

    def visit_Call(self, node):
        name = call_name(node)
        if self.function_stack and name == self.function_stack[-1]:
            self.recursive_functions.add(name)
        if name in SORT_CALLS:
            self.sorts += 1
            self.sorts_in_loop += self.depth > 0
        if name in LOG_CALLS:
            self.log_calls += 1
            self.log_calls_in_loop += self.depth > 0
        if name in HASH_CALLS:
            self.hash_structures += 1
        if name.startswith("heap"):
            self.heap = True
        if name.startswith("bisect") or name.startswith("insort"):
            self.bisect = True
        if name == "deque":
            self.deque = True
        self.generic_visit(node)

    def visit_Dict(self, node):
        self.hash_structures += 1
        self.generic_visit(node)

    def visit_Set(self, node):
        self.hash_structures += 1
        self.generic_visit(node)

    def _branch(self, node):
        self.branches += 1
        self.generic_visit(node)

    visit_If = visit_IfExp = visit_Try = visit_BoolOp = _branch


def estimate_complexity(v: StructureVisitor) -> str:
    # A rough static estimate from loop nesting, recursion and library calls. It assumes every loop
    # runs over the input (it cannot see that `for i in range(26)` is constant), so it is an upper
    # bound on the structure, not a proof. complexityBench.py measures the real growth rate.
    if v.recursive_functions and not v.memoized:
        # Unmemoized recursion: exponential if it branches, but a single self-call is linear.
        # Checked by counting self-calls in the recursive functions' bodies (see analyze()).
        return "recursion"
    depth = v.max_loop_depth
    if depth == 0:
        base = 0
    else:
        base = depth
    has_log_inner = v.log_calls_in_loop > 0 or v.binary_search_loop
    has_sort = v.sorts > 0
    if base == 0:
        if has_sort:
            return "O(n log n)"
        return "O(log n)" if (v.log_calls or v.binary_search_loop) else "O(1)"
    if base == 1:
        if has_log_inner or has_sort:
            return "O(n log n)"
        return "O(n)"
    if base == 2:
        return "O(n^2 log n)" if (has_log_inner or v.sorts_in_loop) else "O(n^2)"
    if base == 3:
        return "O(n^3)"
    return "O(n^4+)"


def count_self_calls(tree: ast.AST, names: set) -> int:
    # Most self-calls inside any one recursive function (2+ means a branching recursion like fib)
    best = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            calls = sum(isinstance(n, ast.Call) and call_name(n) == node.name for n in ast.walk(node))
            best = max(best, calls)
    return best


def analyze(raw: str) -> dict:
    code = extract_code(raw)
    prose = raw.replace(code, "").replace("```python", "").replace("```", "").strip()
    row = {
        "code_lines": len([line for line in code.splitlines() if line.strip()]),
        "code_chars": len(code),
        "prose_chars": len(prose),  # explanation text the model wrote around the code
        **lexical_features(code),
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        row.update(parses=False, complexity_static="unparsable", ast_shape="")
        return row
    v = StructureVisitor()
    v.visit(tree)
    estimate = estimate_complexity(v)
    if estimate == "recursion":
        estimate = "O(2^n)" if count_self_calls(tree, v.recursive_functions) >= 2 else (
            "O(n)" if v.max_loop_depth == 0 else f"O(n^{v.max_loop_depth + 1})" if v.max_loop_depth < 3 else "O(n^4+)")
        estimate = estimate.replace("O(n^1)", "O(n)")
    row.update(
        parses=True,
        max_loop_depth=v.max_loop_depth,
        nested_loops=v.max_loop_depth >= 2,
        for_loops=v.for_loops,
        while_loops=v.while_loops,
        comprehensions=v.comprehensions,
        functions=len(v.functions),
        classes=v.classes,
        recursive=bool(v.recursive_functions),
        memoized=v.memoized,
        sorts=v.sorts,
        sort_in_loop=v.sorts_in_loop > 0,
        binary_search=v.bisect or v.binary_search_loop,
        heap=v.heap,
        deque=v.deque,
        hash_structures=v.hash_structures,
        branches=v.branches,
        complexity_static=estimate,
        # The sequence of AST node types, identifiers dropped: two solutions with the same shape
        # use the same algorithm even if variables are renamed
        ast_shape=" ".join(type(n).__name__ for n in ast.walk(tree)),
    )
    return row


def load_codegen(results_dir: Path) -> pd.DataFrame:
    frames = []
    sets = {"main": "codegen_llama*.csv", "hard": "codegen_hard_llama*.csv"}
    for problem_set, pattern in sets.items():
        sources = [(results_dir, "greedy")] + [(d, d.name) for d in sorted((results_dir / "sampled").glob("seed_*"))]
        for directory, run in sources:
            for path in sorted(directory.glob(pattern)):
                frame = pd.read_csv(path, keep_default_na=False)
                frame["quant"] = path.stem.split("instruct_")[1]
                frame["problem_set"] = problem_set
                frame["run"] = run
                frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["solved"] = (data["all_passed"].astype(str) == "True")
    data["timeouts"] = data["failures"].str.count("timeout")
    return data


def shape_similarity(a: str, b: str) -> float:
    # Similarity of two AST node-type sequences (1.0 = same structure)
    from difflib import SequenceMatcher
    if not a or not b:
        return np.nan
    return SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def structure_classifier(features: pd.DataFrame) -> dict:
    # The "small model": can a classifier tell which quantization wrote a solution from its
    # structure alone? Trained on the sampled runs (10 seeds x 75 problems x 3 quants) with
    # whole problems held out per fold, so it cannot just memorize problems. Accuracy near chance
    # (1/3) means the quantizations write structurally indistinguishable code.
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict

    cols = ["max_loop_depth", "for_loops", "while_loops", "comprehensions", "functions", "classes",
            "recursive", "memoized", "sorts", "binary_search", "heap", "deque", "hash_structures",
            "branches", "code_lines", "code_tokens", "mattr", "distinct_identifiers"]
    data = features[(features["problem_set"] == "main") & (features["run"] != "greedy") & features["parses"].astype(bool)]
    if data["run"].nunique() < 2:
        return {}
    X = data[cols].astype(float).fillna(0).to_numpy()
    y = data["quant"].to_numpy()
    model = RandomForestClassifier(n_estimators=300, random_state=0, min_samples_leaf=3)
    pred = cross_val_predict(model, X, y, groups=data["question_id"], cv=GroupKFold(n_splits=5))
    accuracy = float((pred == y).mean())
    # Permutation baseline: the same model on shuffled labels gives the accuracy expected by chance
    rng = np.random.default_rng(0)
    null = []
    for _ in range(20):
        shuffled = rng.permutation(y)
        null.append(float((cross_val_predict(model, X, shuffled, groups=data["question_id"],
                                             cv=GroupKFold(n_splits=5)) == shuffled).mean()))
    model.fit(X, y)
    importance = sorted(zip(cols, model.feature_importances_), key=lambda t: -t[1])[:6]
    return {"n": len(y), "accuracy": accuracy, "chance_mean": float(np.mean(null)),
            "chance_95": float(np.percentile(null, 95)), "top_features": importance}


def fmt(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False, float_format=lambda v: f"{v:.3f}")


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    data = load_codegen(RESULTS_DIR)
    features = pd.DataFrame([analyze(r) for r in data["raw_response"]])
    keep = ["problem_set", "run", "quant", "question_id", "question_title", "difficulty", "mode", "solved",
            "pass_rate", "timeouts", "output_tokens", "output_seconds", "total_seconds", "done_reason"]
    features = pd.concat([data[keep].reset_index(drop=True), features], axis=1)
    features["quant"] = pd.Categorical(features["quant"], QUANT_ORDER, ordered=True)

    # Same structure as fp16 on the same problem? Only meaningful for the greedy run: in the sampled
    # runs, seed N of one quantization has no relation to seed N of another. Left blank when
    # either solution does not parse.
    greedy = features["run"] == "greedy"
    base = features[greedy & (features["quant"] == "fp16")].set_index(["problem_set", "question_id"])["ast_shape"]
    keys = list(zip(features["problem_set"], features["question_id"]))
    features["shape_similarity_to_fp16"] = [
        shape_similarity(s, base.get(k, "")) if g else np.nan for s, k, g in zip(features["ast_shape"], keys, greedy)]
    features["same_structure_as_fp16"] = features["shape_similarity_to_fp16"].map(
        lambda v: np.nan if pd.isna(v) else float(v == 1.0))
    features["same_code_as_fp16"] = np.nan
    base_raw = data[greedy & (data["quant"] == "fp16")].set_index(["problem_set", "question_id"])["raw_response"]
    features.loc[greedy, "same_code_as_fp16"] = [
        float(r == base_raw.get(k)) for r, k in zip(data.loc[greedy, "raw_response"], [keys[i] for i in np.flatnonzero(greedy)])]
    features.drop(columns="ast_shape").to_csv(OUT_DIR / "code_structure_features.csv", index=False)

    report = ["# Generated-code structure (static analysis, codeStructure.py)", ""]
    numeric = ["output_tokens", "code_lines", "code_tokens", "type_token_ratio", "mattr", "distinct_identifiers",
               "max_loop_depth"]
    flags = ["nested_loops", "recursive", "memoized", "sorts", "binary_search", "hash_structures", "heap"]
    report += [f"Responses with explanation text around the code: {(features['prose_chars'] > 0).sum()} of {len(features)}", ""]
    for problem_set in ["main", "hard"]:
        for run_label, subset in [("greedy run", features["run"] == "greedy"), ("sampled runs, seeds 1-10", features["run"] != "greedy")]:
            part = features[(features["problem_set"] == problem_set) & subset]
            if part.empty:
                continue
            report += [f"## {problem_set} set, {run_label}: means per quantization (n = {len(part)})", ""]
            # Medians too: one answer cut off at the 4096-token cap moves a mean a lot
            table = part.groupby("quant", observed=True)[numeric].mean()
            table.insert(1, "output_tokens_median", part.groupby("quant", observed=True)["output_tokens"].median())
            share = part.assign(**{f: part[f].astype(float) > 0 for f in flags if f in part}).groupby(
                "quant", observed=True)[flags].mean()
            report += [table.round(3).to_string(), "", "Share of solutions using each structure:", "",
                       share.round(3).to_string(), ""]
            if run_label == "greedy run":
                same = part.groupby("quant", observed=True)[
                    ["same_code_as_fp16", "same_structure_as_fp16", "shape_similarity_to_fp16"]].mean()
                report += ["Compared with fp16 on the same problem (identical text / identical AST shape / "
                           "AST similarity 0-1; unparsable code left out of the last two):", "",
                           same.round(3).to_string(), ""]
            counts = pd.crosstab(part["quant"], part["complexity_static"]).reindex(
                columns=[c for c in COMPLEXITY_ORDER + ["unparsable"] if c in set(part["complexity_static"])])
            report += ["Static complexity estimate (count of solutions):", "", counts.to_string(), ""]
            counts.to_csv(OUT_DIR / f"code_static_complexity_{problem_set}_{'greedy' if run_label == 'greedy run' else 'sampled'}.csv")

    # Do nested loops / recursion go with the same accuracy? (professor's question)
    main_sampled = features[(features["problem_set"] == "main") & (features["run"] != "greedy")]
    if not main_sampled.empty:
        report += ["## Accuracy by structure (main set, sampled runs)", ""]
        for flag in ["nested_loops", "recursive", "sorts", "hash_structures"]:
            g = main_sampled.assign(has=main_sampled[flag].astype(float) > 0).groupby(
                ["quant", "has"], observed=True).agg(n=("solved", "size"), solved=("solved", "mean"),
                                                     pass_rate=("pass_rate", lambda s: pd.to_numeric(s).mean() / 100))
            report += [f"{flag}:", g.round(3).to_string(), ""]

    clf = structure_classifier(features)
    if clf:
        report += ["## Can a classifier tell the quantizations apart from code structure?", "",
                   f"Random forest on {clf['n']} sampled-run solutions, 5-fold cross-validation grouped by problem.",
                   f"Accuracy {clf['accuracy']:.3f}; chance (shuffled labels) {clf['chance_mean']:.3f}, "
                   f"95th percentile {clf['chance_95']:.3f}.",
                   "Most used features: " + ", ".join(f"{n} ({w:.2f})" for n, w in clf["top_features"]), ""]

    (OUT_DIR / "code_structure_summary.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
