"""The promise to users (service level objective, SLO), checked per request."""

READING_SPEED = 183.0             # prompt tokens per second, empty default server (see README)
MAX_EXTRA_TTFT = 2.0              # seconds of waiting beyond the unavoidable reading time
MIN_WRITING_SPEED = 8.0           # output tokens per second, per request
MIN_TOKENS_FOR_WRITING_CHECK = 10  # shorter answers are too short to measure a speed

PROMISE = {
    "max_extra_ttft_s": MAX_EXTRA_TTFT,
    "min_writing_speed_tok_s": MIN_WRITING_SPEED,
    "reading_speed_tok_s": READING_SPEED,
}


def extra_ttft(r: dict) -> float | None:
    """Time to first token minus the time an empty server needs to read the prompt."""
    if r["ttft"] is None or r["prompt_tokens"] is None:
        return None
    return round(r["ttft"] - r["prompt_tokens"] / READING_SPEED, 3)


def writing_speed(r: dict) -> float | None:
    """Output tokens per second after the first token. None if the answer is too short."""
    out = r["output_tokens"]
    if r["ttft"] is None or out is None or out < MIN_TOKENS_FOR_WRITING_CHECK:
        return None
    seconds = r["latency"] - r["ttft"]
    if seconds <= 0:
        return None
    return round((out - 1) / seconds, 2)


def within_promise(r: dict) -> bool:
    if r["error"]:
        return False
    extra = extra_ttft(r)
    if extra is None or extra > MAX_EXTRA_TTFT:
        return False
    speed = writing_speed(r)
    return speed is None or speed >= MIN_WRITING_SPEED