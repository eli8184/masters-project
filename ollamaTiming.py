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


def generate_with_retry(client, attempts: int = 3, **kwargs):
    # Ollama starts a new runner process on a random local port each time a model loads. On a
    # shared node that port is occasionally taken ("llama runner process has terminated"), which
    # killed two sampled coding jobs. The model is reloaded on the retry, as on any cold request,
    # so a retried answer is generated the same way.
    import time
    import ollama

    for attempt in range(1, attempts + 1):
        try:
            return client.generate(**kwargs)
        except ollama.ResponseError as e:
            if attempt == attempts or "runner process has terminated" not in str(e):
                raise
            print(f"   Ollama runner failed to start ({e}); retrying ({attempt}/{attempts - 1})")
            time.sleep(5)
