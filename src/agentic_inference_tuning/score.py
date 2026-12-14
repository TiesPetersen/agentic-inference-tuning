"""Score finished runs. For us only: it uses per-request correctness, which the agent never sees.

score = number of requests that are correct AND within the promise.
"""

import argparse
import json
from pathlib import Path

from agentic_inference_tuning.slo import within_promise


def load(run: str) -> list[dict]:
    with Path("runs", run, "requests.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


def row(records: list[dict]) -> dict:
    good = [r for r in records if r["correct"] and within_promise(r)]
    return {
        "requests": len(records),
        "within_promise": sum(within_promise(r) for r in records),
        "correct": sum(r["correct"] for r in records),
        "good": len(good),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run names under runs/")
    args = parser.parse_args()

    for run in args.runs:
        records = load(run)
        total = row(records)
        print(f"\n{run}: score {total['good']} of {total['requests']} requests "
              f"({total['within_promise']} within the promise, {total['correct']} correct)")
        phases = dict.fromkeys(r["phase"] for r in sorted(records, key=lambda r: r["t"]))
        for phase in phases:
            p = row([r for r in records if r["phase"] == phase])
            print(f"  {phase:12} good {p['good']:3} / {p['requests']:3}   "
                  f"within promise {p['within_promise']:3}   correct {p['correct']:3}")


if __name__ == "__main__":
    main()