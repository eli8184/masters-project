import os

# SAMPLING_SEED=N reruns generation with Llama 3.1's recommended sampling settings and seed N
# instead of greedy decoding, into results/sampled/seed_N/. Repeating greedy runs would give
# identical answers, so ten seeds are what measure run-to-run variance. The greedy results in
# results/ stay the main results.
SAMPLING_SEED = os.environ.get("SAMPLING_SEED")
SAMPLING_OPTIONS = {"temperature": 0.6, "top_p": 0.9}


def apply_sampling(options: dict, results_dir):
    # Returns the generation options and results folder for this run
    if not SAMPLING_SEED:
        return options, results_dir
    sampled = {**options, **SAMPLING_OPTIONS, "seed": int(SAMPLING_SEED)}
    return sampled, results_dir / "sampled" / f"seed_{SAMPLING_SEED}"
