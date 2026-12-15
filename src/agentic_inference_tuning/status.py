"""What the agent sees about the running system.

Design rule: the agent only sees what a real operator would see.
No request types, ids or phase names.
Simplification: the agent sees whether each request was correct, and the quality
loss against the default config on the same questions (see README).
"""

import argparse
import json
import time
from pathlib import Path

import httpx

from agentic_inference_tuning import clock
from agentic_inference_tuning.value import (LONG_PROMPT, MAX_QUALITY_LOSS, SLO_LONG_LATENCY,
                                            SLO_SHORT_TTFT, good, goodput, quality_loss)


def load_records(run_dir: Path) -> list[dict]:
    path = run_dir / "requests.jsonl"
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values: list[float], q: float) -> float | None:
    """Simple nearest-rank percentile. With few values, p5 is just the slowest one or two."""
    if not values:
        return None
    values = sorted(values)
    return values[round(q * (len(values) - 1))]


def summarize(records: list[dict], seconds: float) -> dict:
    """One block of numbers over all given requests."""
    if not records:
        return {"requests": 0}
    ok = [r for r in records if not r["error"]]
    prompt = [r["prompt_tokens"] for r in ok if r["prompt_tokens"] is not None]
    return {
        "requests": len(records),
        "errors": len(records) - len(ok),
        "error_examples": sorted({r["error"][:120] for r in records if r["error"]})[:3],
        "goodput": goodput(records),
        "quality": round(sum(r["correct"] for r in records) / len(records), 3),
        "quality_loss_vs_reference": quality_loss(records),
        "ttft_p50": percentile([r["ttft"] for r in ok], 0.50),
        "ttft_p95": percentile([r["ttft"] for r in ok], 0.95),
        "latency_p50": percentile([r["latency"] for r in ok], 0.50),
        "latency_p95": percentile([r["latency"] for r in ok], 0.95),
        "prompt_tokens_p50": percentile(prompt, 0.50),
        "prompt_tokens_max": max(prompt) if prompt else None,
        "output_tok_per_s": round(sum(r["output_tokens"] or 0 for r in ok) / seconds, 1),
    }


def server_state(base_url: str) -> dict:
    """Read the server's own counters from /metrics and /slots."""
    try:
        text = httpx.get(f"{base_url}/metrics", timeout=5).text
        slots = httpx.get(f"{base_url}/slots", timeout=5).json()
    except httpx.HTTPError as exc:
        return {"error": f"server not reachable: {type(exc).__name__}"}
    metrics = {}
    for line in text.splitlines():
        if line.startswith("llamacpp:"):
            name, number = line.split()
            metrics[name.removeprefix("llamacpp:")] = float(number)
    return {
        "slots_total": len(slots),
        "requests_processing": int(metrics.get("requests_processing", 0)),
        "requests_waiting": int(metrics.get("requests_deferred", 0)),
        "context_per_slot": slots[0]["n_ctx"] if slots else None,
    }


def finished_at(r: dict) -> float:
    return r["start"] + r["latency"]


def recent(records: list[dict], seconds: float, now: float) -> list[dict]:
    """Requests that finished in the last `seconds` seconds."""
    return [r for r in records if now - seconds <= finished_at(r) <= now]


def request_table(records: list[dict], n: int, now: float) -> list[dict]:
    """The last n finished requests, with only the fields a server log and grader would have."""
    last = sorted(records, key=finished_at)[-n:]
    return [{
        "arrived_s_ago": round(now - r["start"], 1),
        "prompt_tokens": r["prompt_tokens"],
        "output_tokens": r["output_tokens"],
        "ttft": r["ttft"],
        "latency": r["latency"],
        "correct": r["correct"],
        "good": good(r),
        "error": r["error"][:120] if r["error"] else None,
    } for r in last]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--window", type=float, default=60, help="seconds to look back")
    parser.add_argument("--requests", type=int, default=0, help="also list the last N requests")
    parser.add_argument("--base-url", default="http://localhost:8080")
    args = parser.parse_args()

    records = load_records(Path("runs", args.run))
    now = time.time()
    status = {
        "goal": "maximize goodput score = mean of chat goodput and documents goodput",
        "targets": {f"chat (prompt < {LONG_PROMPT} tokens)": f"correct, first token within {SLO_SHORT_TTFT:g} s",
                    f"documents (prompt >= {LONG_PROMPT} tokens)": f"correct, full answer within {SLO_LONG_LATENCY:g} s"},
        "quality_rule": f"quality_loss_vs_reference <= {MAX_QUALITY_LOSS} over a 300 s window",
        "minute_of_day": round(clock.now(Path("runs", args.run)) / 60, 1),
        "window_seconds": args.window,
        "finished_requests": summarize(recent(records, args.window, now), args.window),
        "server": server_state(args.base_url),
    }
    if args.requests:
        status["last_requests"] = request_table(records, args.requests, now)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()