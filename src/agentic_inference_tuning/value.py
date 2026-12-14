"""The value of one request: what we optimize.

value = correct × (unavoidable time ÷ actual time)

Unavoidable time is what an empty default server needs for this request:
read the prompt, then write the answer. A correct answer that is as fast as that
is worth 1. Twice as slow is worth 0.5. Wrong or failed answers are worth 0.

The quality rule: compared with the default config on the same questions,
we may lose at most 5 points of correctness.
"""

import json
from functools import cache
from pathlib import Path

READING_SPEED = 187.7  # prompt tokens per second, empty default server (see README)
WRITING_SPEED = 21.4   # output tokens per second, empty default server (see README)
REFERENCE_RUN = "default-1"  # the default config on the same traffic (see README)
MAX_QUALITY_LOSS = 0.05      # at most 5 points below the reference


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


@cache
def reference() -> dict[str, bool]:
    """Per question: did the default config answer it correctly?"""
    with Path("runs", REFERENCE_RUN, "requests.jsonl").open() as f:
        records = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r["correct"] for r in records if not r["error"]}


def quality_loss(records: list[dict]) -> float | None:
    """Share of questions the reference got right and we got wrong, minus the reverse.

    Only answered requests count: failed requests are already counted in value.
    Positive means worse than the reference. None if there is nothing to compare.
    """
    ref = reference()
    known = [r for r in records if not r["error"] and r["id"] in ref]
    if not known:
        return None
    lost = sum(ref[r["id"]] and not r["correct"] for r in known)
    won = sum(r["correct"] and not ref[r["id"]] for r in known)
    return round((lost - won) / len(known), 3)
