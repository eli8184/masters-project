import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import theilslopes, wilcoxon

# Summarizes the timed runs from complexityBench.py:
#   1. How long each quantization's code takes to run (timeouts counted at the 6 s limit),
#      paired against fp16 on the same problems.
#   2. The measured growth rate of each solution: the slope of log(time) against log(input size),
#      fitted over its test cases. A slope of 1 means time doubles when the input doubles (linear),
#      2 means quadratic, and so on.
#   3. Whether each solution is as fast as the optimal algorithm (benchmark/codegen_optimal_complexity.json),
#      on the problems whose limits make complexity matter.
# Usage: python complexityAnalysis.py [results_dir]
# Writes results/analysis/complexity_*.csv, complexity_summary.txt and figures/.

RESULTS_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "results").resolve()
TIMINGS_DIR = RESULTS_DIR / "complexity"
OUT_DIR = RESULTS_DIR / "analysis"
FIG_DIR = OUT_DIR / "figures"
LABELS = Path("benchmark/codegen_optimal_complexity.json")
QUANT_ORDER = ["fp16", "q8_0", "q4_k_m"]
QUANT_LABEL = {"fp16": "FP16", "q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}
COLORS = {"fp16": "#2a78d6", "q8_0": "#eb6834", "q4_k_m": "#1baf7a"}  # validated categorical slots 1-3
TIMEOUT_SECONDS = 6
# Cases faster than this are mostly fixed overhead, so they say nothing about growth rate
MIN_SECONDS_FOR_FIT = 1e-3
MIN_POINTS_FOR_FIT = 4
MIN_SIZE_RANGE = 10  # largest input must be at least 10x the smallest
# A solution counts as slower than optimal if its measured exponent exceeds the optimal one by more than this
EXPONENT_TOLERANCE = 0.5
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 10_000, 0

# Why each timed-out solution (main set, greedy run) timed out, classified by reading its code.
# "non_terminating": a loop that never ends, whatever the input size (not a complexity issue).
# "too_slow": a correct-looking loop structure whose growth rate is above the optimal algorithm's.
TIMEOUT_CAUSES = {
    ("3292", "q4_k_m"): ("non_terminating", "while True whose exit condition can never become true"),
    ("3484", "q4_k_m"): ("non_terminating", "while loop that never advances i (times out even at n <= 100)"),
    ("3639", "q4_k_m"): ("too_slow", "inner loop over values for every query: O(q*V) ~ 10^10 vs O(n+q)"),
    ("3647", "q4_k_m"): ("too_slow", "builds an n x V table (10^5 x 10^5) vs O((n+q) log q)"),
    ("abc341_b", "q4_k_m"): ("too_slow", "N x N dynamic programming table, O(N^2) with N = 2*10^5 vs O(N)"),
    ("3495", "q4_k_m"): ("too_slow", "list.index() inside a loop, O(q^2) vs O(q log k)"),
    ("abc378_b", "q8_0"): ("too_slow", "steps day by day up to 10^9 instead of modular arithmetic"),
    ("3462", "fp16"): ("too_slow", "re-sums s[i:] for every i, O(n^2) vs O(n)"),
}


def load_timings(problem_set: str, run: str) -> pd.DataFrame:
    frames = [pd.read_csv(p, keep_default_na=False) for p in sorted(TIMINGS_DIR.glob(f"timings_{problem_set}_{run}_*.csv"))]
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    data["seconds"] = pd.to_numeric(data["seconds"], errors="coerce")
    # A timed-out case ran for at least the limit; count it at the limit (a lower bound)
    data.loc[data["status"] == "timeout", "seconds"] = TIMEOUT_SECONDS
    data["quant"] = pd.Categorical(data["quant"], QUANT_ORDER, ordered=True)
    return data


def fit_exponent(cases: pd.DataFrame) -> dict:
    # Theil-Sen slope of log10(time) on log10(n): the median of all pairwise slopes, so a few noisy
    # cases cannot drag it. Runtime errors are left out (they stop early); wrong answers are kept,
    # since a wrong algorithm still has a running time.
    usable = cases[cases["status"].isin(["passed", "wrong_answer"]) & (cases["seconds"] >= MIN_SECONDS_FOR_FIT)]
    usable = usable[pd.to_numeric(usable["input_n"]) > 0]
    n = pd.to_numeric(usable["input_n"]).to_numpy(float)
    if len(usable) < MIN_POINTS_FOR_FIT or n.max() / n.min() < MIN_SIZE_RANGE:
        return {"exponent": np.nan, "fit_points": len(usable)}
    slope, _, low, high = theilslopes(np.log10(usable["seconds"].to_numpy(float)), np.log10(n))
    return {"exponent": slope, "exponent_low": low, "exponent_high": high, "fit_points": len(usable)}


def per_solution(data: pd.DataFrame, labels: dict) -> pd.DataFrame:
    rows = []
    for (quant, qid), cases in data.groupby(["quant", "question_id"], observed=True):
        if (cases["status"] == "skipped_unsafe").any():
            continue
        label = labels.get(qid, {})
        row = {"quant": quant, "question_id": qid, "question_title": cases["question_title"].iloc[0],
               "difficulty": cases["difficulty"].iloc[0], "tests": len(cases),
               "passed": (cases["status"] == "passed").sum(), "timeouts": (cases["status"] == "timeout").sum(),
               "runtime_errors": (cases["status"] == "runtime_error").sum(),
               # Errored cases have no meaningful time; the sum covers cases that ran to the end or timed out
               "total_seconds": cases.loc[cases["status"] != "runtime_error", "seconds"].sum(),
               "max_seconds": cases["seconds"].max(),
               "optimal": label.get("optimal", ""), "optimal_exponent": label.get("exponent", np.nan),
               "complexity_matters": label.get("matters", np.nan)}
        row["solved"] = row["passed"] == row["tests"]
        row.update(fit_exponent(cases))
        rows.append(row)
    table = pd.DataFrame(rows)
    table["optimal_exponent"] = pd.to_numeric(table["optimal_exponent"], errors="coerce")
    # Slower than optimal: timed out, or measured to grow clearly faster than the optimal algorithm
    too_steep = table["exponent"] > table["optimal_exponent"] + EXPONENT_TOLERANCE
    table["slower_than_optimal"] = (table["timeouts"] > 0) | too_steep.fillna(False)
    return table


def paired_ratio(solutions: pd.DataFrame, quant: str, problems=None) -> dict:
    # Per problem, log2 of (this quant's total running time / fp16's): 0 = same speed, 1 = twice as
    # slow. Mean over problems with a bootstrap CI, plus the Wilcoxon signed-rank test.
    a = solutions[solutions["quant"] == quant].set_index("question_id")["total_seconds"]
    b = solutions[solutions["quant"] == "fp16"].set_index("question_id")["total_seconds"]
    both = pd.concat([a, b], axis=1, keys=["q", "fp16"], join="inner")
    if problems is not None:
        both = both[both.index.isin(problems)]
    both = both[(both["q"] > 0) & (both["fp16"] > 0)]
    if len(both) < 2:
        return {"problems": len(both)}
    ratio = np.log2(both["q"] / both["fp16"]).to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = rng.choice(ratio, size=(BOOTSTRAP_SAMPLES, len(ratio))).mean(axis=1)
    p = wilcoxon(ratio).pvalue if np.any(ratio != 0) else 1.0
    return {"problems": len(both), "mean_log2_ratio": ratio.mean(),
            "ci_low": np.percentile(means, 2.5), "ci_high": np.percentile(means, 97.5),
            "times_slower_geomean": 2 ** ratio.mean(), "wilcoxon_p": p}


def figures(solutions: pd.DataFrame, data: pd.DataFrame, structure: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a85", "axes.labelcolor": "#3d3d3a", "xtick.color": "#5c5c58",
                         "ytick.color": "#5c5c58", "axes.titleweight": "bold", "axes.titlesize": 12})
    labels = [QUANT_LABEL[q] for q in QUANT_ORDER]
    x = np.arange(len(QUANT_ORDER))

    # Figure 1: timed-out tests and total running time, per quantization (two panels, one axis each)
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    # Left: timed-out cases split by cause (solid = slower algorithm, hatched = loop that never ends)
    ax = axes[0]
    for i, q in enumerate(QUANT_ORDER):
        rows = solutions[solutions["quant"] == q]
        slow = rows.loc[rows["timeout_cause"] != "non_terminating", "timeouts"].sum()
        stuck = rows.loc[rows["timeout_cause"] == "non_terminating", "timeouts"].sum()
        ax.bar(i, slow, width=0.55, color=COLORS[q], edgecolor="white", linewidth=2)
        if stuck:
            ax.bar(i, stuck, bottom=slow, width=0.55, color="white", edgecolor=COLORS[q], hatch="///", linewidth=1.5)
            ax.text(i + 0.32, slow + stuck / 2, f"{stuck} infinite loop", va="center", fontsize=9, color="#3d3d3a")
            ax.text(i + 0.32, slow / 2, f"{slow} slow algorithm", va="center", fontsize=9, color="#3d3d3a")
        ax.text(i, slow + stuck, f"{slow + stuck}", ha="center", va="bottom", fontsize=11, color="#3d3d3a")
    ax.legend(handles=[Patch(facecolor="#8a8a85", label="slower algorithm"),
                       Patch(facecolor="white", edgecolor="#8a8a85", hatch="///", label="never terminates")],
              frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Test cases over the 6 s limit", loc="left")
    # Right: total running time
    total = [solutions.loc[solutions["quant"] == q, "total_seconds"].sum() / 60 for q in QUANT_ORDER]
    bars = axes[1].bar(x, total, width=0.55, color=[COLORS[q] for q in QUANT_ORDER], edgecolor="white", linewidth=2)
    for bar, v in zip(bars, total):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.1f}",
                     ha="center", va="bottom", color="#3d3d3a", fontsize=11)
    axes[1].set_title("Total running time, all tests (min)", loc="left")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.5, 2.9)
        ax.yaxis.grid(True, color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.margins(y=0.15)
    fig.suptitle("Main set, 75 problems (greedy run): generated code re-executed with timing", x=0.01, ha="left",
                 fontsize=10, color="#5c5c58")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "execution_time_by_quant.png", dpi=200)
    plt.close(fig)

    # Figure 2: log-log running time vs input size for the Q4 solution with the most timeouts caused by a
    # slow algorithm (an infinite loop says nothing about growth rate)
    candidates = solutions[(solutions["quant"] == "q4_k_m") & (solutions["timeout_cause"] == "too_slow")]
    worst = candidates.sort_values("timeouts", ascending=False).iloc[0]
    qid = worst["question_id"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    markers = {"fp16": "o", "q8_0": "s", "q4_k_m": "^"}
    for q in QUANT_ORDER:
        cases = data[(data["question_id"] == qid) & (data["quant"] == q) & data["status"].isin(["passed", "wrong_answer", "timeout"])]
        n = pd.to_numeric(cases["input_n"])
        ax.scatter(n, cases["seconds"], s=36, marker=markers[q], color=COLORS[q], edgecolor="white", linewidth=1,
                   label=f"{QUANT_LABEL[q]} ({int((cases['status'] == 'timeout').sum())} timeouts)", zorder=3)
    ax.axhline(TIMEOUT_SECONDS, color="#8a8a85", linewidth=1, linestyle="--")
    ax.text(0.99, TIMEOUT_SECONDS * 1.15, "6 s limit", color="#5c5c58", fontsize=9, ha="right",
            transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Input size n (log scale)")
    ax.set_ylabel("Running time, s (log scale)")
    import textwrap
    ax.set_title(f"{worst['question_title']} ({qid})", loc="left", fontsize=11, pad=34)
    note = textwrap.fill(f"One point per test case. Q4_K_M {worst['timeout_note']}", 80)
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=8.5, color="#5c5c58", va="bottom")
    ax.grid(True, which="major", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"loglog_{qid}.png", dpi=200)
    plt.close(fig)

    # Figure 3: share of solutions using each structure (sampled runs), grouped bars
    if structure is not None and not structure.empty:
        flags = {"nested_loops": "Nested loops", "sorts": "Sorting", "hash_structures": "Hash map / set",
                 "recursive": "Recursion", "binary_search": "Binary search"}
        part = structure[(structure["problem_set"] == "main") & (structure["run"] != "greedy")]
        if not part.empty:
            fig, ax = plt.subplots(figsize=(8, 3.8))
            width = 0.26
            xs = np.arange(len(flags))
            for i, q in enumerate(QUANT_ORDER):
                rows = part[part["quant"] == q]
                # Flags are saved as "True"/"False", counts as numbers; both mean "used" when true/positive
                vals = [(rows[f].astype(str).replace({"True": "1", "False": "0", "": "0"}).astype(float) > 0).mean() * 100
                        for f in flags]
                bars = ax.bar(xs + (i - 1) * width, vals, width=width - 0.02, color=COLORS[q], label=QUANT_LABEL[q],
                              edgecolor="white", linewidth=1)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.0f}", ha="center",
                            va="bottom", fontsize=8, color="#3d3d3a")
            ax.set_xticks(xs, flags.values())
            ax.set_ylabel("% of solutions")
            ax.set_title("Code structures by quantization", loc="left", fontsize=12, pad=20)
            ax.text(0, 1.02, "750 solutions each: 75 problems x 10 sampled runs", transform=ax.transAxes,
                    fontsize=9, color="#5c5c58", va="bottom")
            ax.yaxis.grid(True, color="#e6e5e0", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.legend(frameon=False, ncols=3, loc="upper right")
            ax.margins(y=0.15)
            fig.tight_layout()
            fig.savefig(FIG_DIR / "code_structures_by_quant.png", dpi=200)
            plt.close(fig)


def fmt(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False, float_format=lambda v: f"{v:.3f}")


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["problems"] if LABELS.exists() else {}
    structure_path = OUT_DIR / "code_structure_features.csv"
    structure = pd.read_csv(structure_path, keep_default_na=False) if structure_path.exists() else None

    report = ["# Execution time and time complexity of the generated code (complexityAnalysis.py)", ""]
    data = load_timings("main", "greedy")
    solutions = per_solution(data, labels)
    solutions.to_csv(OUT_DIR / "complexity_per_solution_main.csv", index=False)

    # Which problems had the same code as fp16 (a control: there any timing gap is measurement noise)
    identical = set()
    if structure is not None:
        s = structure[(structure["problem_set"] == "main") & (structure["run"] == "greedy")]
        same = s.pivot_table(index="question_id", columns="quant", values="same_code_as_fp16", aggfunc="first")
        identical = {q: set(same.index[same[q].astype(float) == 1]) for q in ["q8_0", "q4_k_m"] if q in same}

    overall = solutions.groupby("quant", observed=True).agg(
        solutions=("question_id", "size"), tests=("tests", "sum"), timeouts=("timeouts", "sum"),
        problems_with_timeouts=("timeouts", lambda t: (t > 0).sum()), total_minutes=("total_seconds", lambda s: s.sum() / 60),
        median_problem_seconds=("total_seconds", "median")).reset_index()
    overall.to_csv(OUT_DIR / "complexity_execution_overall.csv", index=False)
    report += ["## Running time of the generated code, main set (greedy run)", "",
               "Timeouts counted at the 6 s limit. Runtime-error cases left out of the time sums.", "", fmt(overall), ""]

    paired = []
    for q in ["q8_0", "q4_k_m"]:
        for subset, problems in [("all problems", None),
                                 ("code identical to fp16 (noise control)", identical.get(q, set())),
                                 ("code different from fp16", set(solutions["question_id"]) - identical.get(q, set())),
                                 ("complexity matters", {k for k, v in labels.items() if v.get("matters")})]:
            paired.append({"quant": q, "subset": subset, **paired_ratio(solutions, q, problems)})
    paired = pd.DataFrame(paired)
    paired.to_csv(OUT_DIR / "complexity_paired_vs_fp16.csv", index=False)
    report += ["## Paired running time vs fp16 (log2 ratio per problem; 0 = same, 1 = 2x slower)", "", fmt(paired), ""]

    causes = [TIMEOUT_CAUSES.get((qid, str(q)), ("unclassified", "")) for qid, q in zip(solutions["question_id"], solutions["quant"])]
    solutions["timeout_cause"] = [c[0] if t > 0 else "" for c, t in zip(causes, solutions["timeouts"])]
    solutions["timeout_note"] = [c[1] if t > 0 else "" for c, t in zip(causes, solutions["timeouts"])]
    # A non-terminating loop is a logic bug, not a slow algorithm, so it does not count as slower than optimal
    solutions.loc[solutions["timeout_cause"] == "non_terminating", "slower_than_optimal"] = \
        solutions["exponent"] > solutions["optimal_exponent"] + EXPONENT_TOLERANCE
    timed_out = solutions[solutions["timeouts"] > 0].sort_values(["quant", "question_id"])
    report += ["## Solutions with timeouts (cause classified by reading the code)", "",
               fmt(timed_out[["quant", "question_id", "question_title", "timeouts", "tests", "passed",
                              "timeout_cause", "timeout_note"]]), ""]
    by_cause = timed_out.pivot_table(index="quant", columns="timeout_cause", values="timeouts", aggfunc="sum",
                                     fill_value=0, observed=False).reset_index()
    report += ["Timed-out test cases by cause:", "", fmt(by_cause), ""]

    fitted = solutions.dropna(subset=["exponent"])
    exp_table = fitted.groupby("quant", observed=True).agg(
        fitted=("exponent", "size"), median_exponent=("exponent", "median"), mean_exponent=("exponent", "mean")).reset_index()
    report += [f"## Measured growth exponent (log-log slope; needs >= {MIN_POINTS_FOR_FIT} cases over "
               f"{MIN_SECONDS_FOR_FIT * 1000:.0f} ms spanning >= {MIN_SIZE_RANGE}x in size)", "", fmt(exp_table), ""]

    matters = solutions[solutions["complexity_matters"] == True]  # noqa: E712
    if not matters.empty:
        opt = matters.groupby("quant", observed=True).agg(
            problems=("question_id", "size"), slower_than_optimal=("slower_than_optimal", "sum"),
            solved=("solved", "sum")).reset_index()
        report += ["## Problems where complexity matters (16): solutions slower than the optimal algorithm", "",
                   fmt(opt), ""]
        # Paired on the same problems: exact sign test on the problems where exactly one of the two is slow
        from scipy.stats import binomtest
        slow = matters.pivot_table(index="question_id", columns="quant", values="slower_than_optimal",
                                   aggfunc="first", observed=True).astype(bool)
        for q in ["q8_0", "q4_k_m"]:
            only_q, only_fp16 = int((slow[q] & ~slow["fp16"]).sum()), int((~slow[q] & slow["fp16"]).sum())
            p = binomtest(only_q, only_q + only_fp16).pvalue if only_q + only_fp16 else 1.0
            report.append(f"{q} vs fp16: slower than optimal only for {q} on {only_q} problems, only for fp16 on "
                          f"{only_fp16}; exact sign test p = {p:.3f}")
        report.append("")
        detail = matters.pivot_table(index=["question_id", "question_title", "optimal"], columns="quant",
                                     values=["exponent", "timeouts"], observed=True, aggfunc="first")
        detail.columns = [f"{v}_{q}" for v, q in detail.columns]
        detail = detail.reset_index()
        detail.to_csv(OUT_DIR / "complexity_matters_detail.csv", index=False)
        report += ["Per problem (measured exponent, blank = not fittable; timeouts):", "", fmt(detail), ""]

    if structure is not None:
        static = structure[(structure["problem_set"] == "main") & (structure["run"] == "greedy")][
            ["quant", "question_id", "complexity_static", "max_loop_depth", "recursive", "sorts"]]
        merged = solutions.merge(static, on=["quant", "question_id"], how="left")
        merged.to_csv(OUT_DIR / "complexity_per_solution_main.csv", index=False)

    hard = load_timings("hard", "greedy")
    if not hard.empty:
        hard_solutions = per_solution(hard, {})
        hard_solutions.to_csv(OUT_DIR / "complexity_per_solution_hard.csv", index=False)
        hard_overall = hard_solutions.groupby("quant", observed=True).agg(
            tests=("tests", "sum"), timeouts=("timeouts", "sum"), problems_with_timeouts=("timeouts", lambda t: (t > 0).sum()),
            total_minutes=("total_seconds", lambda s: s.sum() / 60)).reset_index()
        report += ["## Hard set (25 problems, greedy run)", "", fmt(hard_overall), "",
                   fmt(pd.DataFrame([{"quant": q, **paired_ratio(hard_solutions, q)} for q in ["q8_0", "q4_k_m"]])), ""]

    figures(solutions, data, structure)
    (OUT_DIR / "complexity_summary.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
