# Latency fields recorded with every generated answer, from the timings Ollama returns
# (durations are reported in nanoseconds). Models are unloaded before each request, so the
# load time is kept separate from the time spent reading the prompt and writing the answer.

TIMING_FIELDS = [
    "load_seconds",
    "prompt_tokens",
    "prompt_seconds",
    "output_tokens",
    "output_seconds",
    "output_tokens_per_second",
    "total_seconds",
    "done_reason",
]


def timing_fields(response) -> dict:
    def seconds(ns):
        return round((ns or 0) / 1e9, 3)

    output_seconds = seconds(response.eval_duration)
    return {
        "load_seconds": seconds(response.load_duration),
        "prompt_tokens": response.prompt_eval_count,
        "prompt_seconds": seconds(response.prompt_eval_duration),
        "output_tokens": response.eval_count,
        "output_seconds": output_seconds,
        "output_tokens_per_second": round(response.eval_count / output_seconds, 2) if output_seconds else "",
        "total_seconds": seconds(response.total_duration),
        # "length" means the answer was cut off at num_predict
        "done_reason": response.done_reason,
    }
