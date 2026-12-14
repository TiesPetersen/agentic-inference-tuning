"""The value of one request: what we optimize.

value = correct × (unavoidable time ÷ actual time)

Unavoidable time is what an empty default server needs for this request:
read the prompt, then write the answer. A correct answer that is as fast as that
is worth 1. Twice as slow is worth 0.5. Wrong or failed answers are worth 0.
"""

READING_SPEED = 187.7  # prompt tokens per second, empty default server (see README)
WRITING_SPEED = 21.4   # output tokens per second, empty default server (see README)


def unavoidable_time(r: dict) -> float:
    return r["prompt_tokens"] / READING_SPEED + (r["output_tokens"] or 0) / WRITING_SPEED


def speed_factor(r: dict) -> float | None:
    """Unavoidable time divided by actual time, at most 1. None if the request failed."""
    if r["error"] or r["prompt_tokens"] is None or not r["latency"]:
        return None
    return round(min(1.0, unavoidable_time(r) / r["latency"]), 3)


def value(r: dict) -> float:
    factor = speed_factor(r)
    if factor is None or not r["correct"]:
        return 0.0
    return factor