"""Score finished runs: the sum of the value of all requests, in total and per phase.

Phases are hidden from the agent, so this file is for analysis only.
"""

import argparse
import json
from pathlib import Path

from agentic_inference_tuning.value import speed_factor, value


def load(run: str) -> list[dict]:
    with Path("runs", run, "requests.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


def row(records: list[dict]) -> dict:
    factors = [f for f in map(speed_factor, records) if f is not None]
    return {
        "requests": len(records),
        "score": round(sum(map(value, records)), 1),
        "quality": round(sum(r["correct"] for r in records) / len(records), 2),
        "speed": round(sum(factors) / len(factors), 2) if factors else 0.0,
        "errors": sum(1 for r in records if r["error"]),
    }


def show(name: str, p: dict) -> str:
    return (f"{name:12} score {p['score']:6.1f} of {p['requests']:3}   "
            f"quality {p['quality']:.2f}   speed {p['speed']:.2f}   errors {p['errors']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run names under runs/")
    args = parser.parse_args()

    for run in args.runs:
        records = load(run)
        print(f"\n{run}\n  {show('total', row(records))}")
        phases = dict.fromkeys(r["phase"] for r in sorted(records, key=lambda r: r["t"]))
        for phase in phases:
            print("  " + show(phase, row([r for r in records if r["phase"] == phase])))


if __name__ == "__main__":
    main()