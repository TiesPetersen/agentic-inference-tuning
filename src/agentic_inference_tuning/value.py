"""What we optimize: useful work delivered, in seconds.

Every request has an unavoidable time: what an empty default server needs for it
(read the prompt, then write the answer). A correct request is worth its
unavoidable time in seconds, reduced by how much slower it was:

    work  = unavoidable time × value
    value = correct × (unavoidable time ÷ actual time), at most 1

So a long request counts more than a short one, as it needs more server time.
Wrong or failed requests deliver no work. The score of a run is the sum of work,
often shown as a share of the most work possible.

The quality rule: compared with the default config on the same questions,
we may lose at most 5 points of correctness.
"""

import json
from functools import cache
from pathlib import Path

READING_SPEED = 187.7  # prompt tokens per second, empty default server (see README)
WRITING_SPEED = 21.4   # output tokens per second, empty default server (see README)
REFERENCE_RUN = "default-2"  # the default config on the same traffic (see README)
MAX_QUALITY_LOSS = 0.05      # at most 5 points below the reference


@cache
def reference() -> dict[str, dict]:
    """The default config's record of each question, by question id."""
    # The main reference, plus reference runs for other question sets (runs/ref-*).
    records = []
    for path in [Path("runs", REFERENCE_RUN, "requests.jsonl"), *Path("runs").glob("ref-*/requests.jsonl")]:
        with path.open() as f:
            records += [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in records if not r["error"]}


def unavoidable_time(r: dict) -> float:
    """From this request's own token counts, or the reference's if it failed early."""
    if r["prompt_tokens"] is None or r["output_tokens"] is None:
        r = reference().get(r["id"], r)
    if r["prompt_tokens"] is None:
        return 0.0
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


def work(r: dict) -> float:
    """Seconds of useful work this request delivered."""
    return unavoidable_time(r) * value(r)


def work_share(records: list[dict]) -> float | None:
    """Work delivered as a share of the most work possible for these requests."""
    possible = sum(map(unavoidable_time, records))
    if not possible:
        return None
    return round(sum(map(work, records)) / possible, 3)


def quality_loss(records: list[dict]) -> float | None:
    """Share of questions the reference got right and we got wrong, minus the reverse.

    Only answered requests count: failed requests are already counted in work.
    Positive means worse than the reference. None if there is nothing to compare.
    """
    ref = reference()
    known = [r for r in records if not r["error"] and r["id"] in ref]
    if not known:
        return None
    lost = sum(ref[r["id"]]["correct"] and not r["correct"] for r in known)
    won = sum(r["correct"] and not ref[r["id"]]["correct"] for r in known)
    return round((lost - won) / len(known), 3)


# ---------- goodput: the score from December 15 on ----------
# Standard in inference serving: the share of requests that are correct AND meet
# their latency target (SLO). Two customer types, told apart by prompt length,
# each with its own target. Both types weigh 50%: the score is the mean of the two.
LONG_PROMPT = 1000        # prompt tokens; from here on a request is a "document"
SLO_SHORT_TTFT = 10.0     # chat: first word within 10 s
SLO_LONG_LATENCY = 120.0  # document: full answer within 120 s (7,000-token documents take ~42 s alone)


def prompt_tokens(r: dict) -> int | None:
    if r.get("prompt_tokens") is not None:
        return r["prompt_tokens"]
    ref = reference().get(r["id"])
    return ref["prompt_tokens"] if ref else None


def is_long(r: dict) -> bool:
    tokens = prompt_tokens(r)
    if tokens is None:
        return r.get("kind") == "needle"
    return tokens >= LONG_PROMPT


def good(r: dict) -> bool:
    """Correct and within its latency target."""
    if r["error"] or not r["correct"]:
        return False
    if is_long(r):
        return r["latency"] is not None and r["latency"] <= SLO_LONG_LATENCY
    return r["ttft"] is not None and r["ttft"] <= SLO_SHORT_TTFT


def goodput(records: list[dict]) -> dict:
    """Goodput per customer type and the score (their mean, over the types present)."""
    out = {}
    for name, part in (("chat", [r for r in records if not is_long(r)]),
                       ("documents", [r for r in records if is_long(r)])):
        out[name] = round(sum(map(good, part)) / len(part), 3) if part else None
        out[f"{name}_requests"] = len(part)
    present = [out[k] for k in ("chat", "documents") if out[k] is not None]
    out["score"] = round(sum(present) / len(present), 3) if present else None
    return out
