import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Summarizes the benchmark CSVs in results/: scores by question type, with 95% bootstrap
# confidence intervals, and each quantization's paired difference from fp16.
# Usage: python analyzeResults.py [results_dir]   (writes <results_dir>/analysis/)

RESULTS_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "results").resolve()
OUT_DIR = RESULTS_DIR / "analysis"
QUANT_ORDER = ["fp16", "q8_0", "q4_k_m"]
BASELINE = "fp16"
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 0

READING_METRICS = ["correctness", "token_f1", "token_recall", "faithfulness", "groundedness", "answer_relevancy"]
FACT_METRICS = ["fact_accuracy", "soundness"]
CODING_METRICS = ["solved", "pass_rate"]
LATENCY_METRICS = ["load_seconds", "prompt_seconds", "output_seconds", "output_tokens", "output_tokens_per_second", "total_seconds"]
# Per-run means compared across the sampled runs (results/sampled/seed_N/)
VARIANCE_METRICS = {
    "readcomp_scores_*.csv": ["correctness", "token_f1"],
    "readcomp_facts_*.csv": FACT_METRICS,
    "codegen_llama*.csv": CODING_METRICS,
}


def quant_of(path: Path) -> str:
    return path.stem.split("instruct_")[1]


def load(pattern: str, directory: Path = RESULTS_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob(pattern)):
        frame = pd.read_csv(path, keep_default_na=False)
        frame["quant"] = quant_of(path)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    if "all_passed" in data:
        data["solved"] = (data["all_passed"].astype(str) == "True").astype(float)
        data["pass_rate"] = pd.to_numeric(data["pass_rate"]) / 100
    data["quant"] = pd.Categorical(data["quant"], [q for q in QUANT_ORDER if q in set(data["quant"])], ordered=True)
    return data


def bootstrap_ci(values: np.ndarray, rng) -> tuple[float, float]:
    # Percentile bootstrap over items: how much the mean depends on which items were sampled
    if len(values) < 2:
        return np.nan, np.nan
    means = rng.choice(values, size=(BOOTSTRAP_SAMPLES, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarize(data: pd.DataFrame, metrics: list[str], group_cols: list[str], key: str) -> pd.DataFrame:
    # Mean, 95% CI and n per quantization (and group), plus the paired difference from fp16 on the
    # same items. Blank scores (e.g. faithfulness of a refusal) are left out of that metric.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    groups = data.groupby(group_cols, observed=True) if group_cols else [((), data)]
    for group_key, group in groups:
        group_key = group_key if isinstance(group_key, tuple) else (group_key,)
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            by_quant = {q: values[group["quant"] == q].set_axis(group.loc[group["quant"] == q, key]).dropna()
                        for q in group["quant"].cat.categories}
            for quant, scores in by_quant.items():
                if scores.empty:
                    continue
                low, high = bootstrap_ci(scores.to_numpy(), rng)
                row = dict(zip(group_cols, group_key))
                row.update(metric=metric, quant=quant, n=len(scores), mean=scores.mean(), ci_low=low, ci_high=high)
                if quant != BASELINE and BASELINE in by_quant:
                    paired = pd.concat([scores, by_quant[BASELINE]], axis=1, join="inner").dropna()
                    diff = (paired.iloc[:, 0] - paired.iloc[:, 1]).to_numpy()
                    d_low, d_high = bootstrap_ci(diff, rng)
                    row.update(diff_vs_fp16=diff.mean() if len(diff) else np.nan, diff_ci_low=d_low, diff_ci_high=d_high)
                rows.append(row)
    return pd.DataFrame(rows)


def latency_table(data: pd.DataFrame) -> pd.DataFrame:
    # Mean and median of each timing field per quantization (answers cut off at the length cap
    # are counted; done_reason says which they are)
    present = [m for m in LATENCY_METRICS if m in data]
    if not present:
        return pd.DataFrame()
    timings = data[["quant"] + present].copy()
    timings[present] = timings[present].apply(pd.to_numeric, errors="coerce")
    table = timings.groupby("quant", observed=True)[present].agg(["mean", "median"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    if "done_reason" in data:
        table["capped_answers"] = data.groupby("quant", observed=True)["done_reason"].apply(lambda r: (r == "length").sum())
    return table.reset_index()


def variance_table(sampled_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    # Each sampled run's mean per quantization, then the spread of those means across runs.
    # A run's file counts only if it has every item of the main (greedy) run: an interrupted or
    # still-running file would average over a different subset of items. Skipped files are returned.
    per_run, skipped = [], []
    for pattern, metrics in VARIANCE_METRICS.items():
        main = load(pattern)
        expected = main.groupby("quant", observed=True).size() if not main.empty else pd.Series(dtype=int)
        for run_dir in sorted(sampled_dir.glob("seed_*")):
            data = load(pattern, run_dir)
            if data.empty:
                continue
            for quant, rows in data.groupby("quant", observed=True):
                if quant not in expected or len(rows) != expected[quant]:
                    skipped.append(f"{run_dir.name} {pattern} [{quant}]: {len(rows)}/{expected.get(quant, '?')} items")
                    continue
                for metric in metrics:
                    if metric in rows:
                        per_run.append({"run": run_dir.name, "metric": metric, "quant": quant,
                                        "mean": pd.to_numeric(rows[metric], errors="coerce").mean()})
    if not per_run:
        return pd.DataFrame(), skipped
    per_run = pd.DataFrame(per_run)
    per_run["quant"] = pd.Categorical(per_run["quant"], QUANT_ORDER, ordered=True)
    table = per_run.groupby(["metric", "quant"], observed=True)["mean"].agg(
        runs="count", mean="mean", sd="std", min="min", max="max").reset_index()
    return table, skipped


def fmt(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False, float_format=lambda v: f"{v:.3f}")


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    report = []

    reading = load("readcomp_scores_*.csv")
    if not reading.empty:
        reading["answerable"] = reading["answerable"].astype(str).map({"True": "answerable", "False": "unanswerable"})
        tables = {
            "reading_overall": summarize(reading, READING_METRICS, [], "question_id"),
            "reading_by_task": summarize(reading, READING_METRICS, ["task"], "question_id"),
            "reading_by_answerable": summarize(reading, ["correctness"], ["answerable"], "question_id"),
            "reading_by_answerable_task": summarize(reading, ["correctness"], ["answerable", "task"], "question_id"),
            "reading_by_topic": summarize(reading, ["correctness"], ["document_topic"], "question_id"),
        }
        behavior = pd.crosstab(reading["quant"], reading["answer_behavior"])
        behavior.to_csv(OUT_DIR / "reading_answer_behavior.csv")
        report += ["# Reading comprehension", "", "## Answer behavior (counts)", "", behavior.to_string(), ""]
        for name, table in tables.items():
            table.to_csv(OUT_DIR / f"{name}.csv", index=False)
            report += [f"## {name}", "", fmt(table), ""]

    facts = load("readcomp_facts_*.csv")
    if not facts.empty:
        tables = {
            "reading_facts_overall": summarize(facts, FACT_METRICS, [], "question_id"),
            "reading_facts_by_task": summarize(facts, FACT_METRICS, ["task"], "question_id"),
            "reading_facts_by_behavior": summarize(facts, ["soundness"], ["answer_behavior"], "question_id"),
        }
        claims = facts.assign(**{c: pd.to_numeric(facts[c], errors="coerce") for c in
                                 ["claims_total", "claims_correct", "claims_incorrect", "claims_unsupported"]})
        claim_counts = claims.groupby("quant", observed=True)[
            ["claims_total", "claims_correct", "claims_incorrect", "claims_unsupported"]].sum().reset_index()
        tables["reading_claim_counts"] = claim_counts
        report += ["# Reading comprehension: key facts (X of Y) and soundness", ""]
        for name, table in tables.items():
            table.to_csv(OUT_DIR / f"{name}.csv", index=False)
            report += [f"## {name}", "", fmt(table), ""]

    coding = load("codegen_llama*.csv")
    if not coding.empty:
        tables = {
            "coding_overall": summarize(coding, CODING_METRICS, [], "question_id"),
            "coding_by_difficulty": summarize(coding, CODING_METRICS, ["difficulty"], "question_id"),
            "coding_by_platform": summarize(coding, CODING_METRICS, ["platform"], "question_id"),
        }
        report += ["# Code generation", ""]
        for name, table in tables.items():
            table.to_csv(OUT_DIR / f"{name}.csv", index=False)
            report += [f"## {name}", "", fmt(table), ""]

    hard = load("codegen_hard_*.csv")
    if not hard.empty:
        table = summarize(hard, CODING_METRICS, [], "question_id")
        table.to_csv(OUT_DIR / "coding_hard.csv", index=False)
        report += ["## coding_hard (separate hard-problem set)", "", fmt(table), ""]

    latency = {
        "latency_reading": latency_table(load("readcomp_llama*.csv")),
        "latency_coding": latency_table(coding),
    }
    for name, table in latency.items():
        if not table.empty:
            table.to_csv(OUT_DIR / f"{name}.csv", index=False)
            report += [f"## {name} (seconds)", "", fmt(table), ""]

    variance, skipped = variance_table(RESULTS_DIR / "sampled")
    if not variance.empty:
        variance.to_csv(OUT_DIR / "variance_across_sampled_runs.csv", index=False)
        report += ["# Run-to-run variance (sampled runs, temperature 0.6)", "", fmt(variance), ""]
    if skipped:
        report += ["Incomplete sampled runs left out of the variance table:", *[f"  {s}" for s in skipped], ""]

    (OUT_DIR / "summary.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"Tables written to: {OUT_DIR}")
