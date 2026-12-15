"""Replay a day of traffic: phases with arrival rates, sent open-loop."""

import argparse
import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from agentic_inference_tuning.client import send


@dataclass(frozen=True)
class Phase:
    name: str
    minutes: float
    math_per_min: float    # short requests per minute
    needle_per_min: float  # long requests per minute
    long_per_min: float = 0  # chat with a long shared prompt, per minute
    exact: bool = False      # same number of requests on every seed; only the times are random


DAY = [
    Phase("quiet", 5, 6, 0),
    Phase("busy", 5, 20, 0),
    Phase("long-burst", 5, 8, 1),
    Phase("quiet-again", 5, 6, 1),
]

# Small scenarios for the proofs: each isolates one effect.
SCENARIOS = {
    "day": DAY,
    "swap": [Phase("chat", 6, 20, 0), Phase("documents", 6, 0, 1.5)],
    "swap2": [Phase("chat", 6, 24, 0, exact=True), Phase("documents", 6, 0, 1.5, exact=True)],
    "flip": [Phase("one-user", 6, 3, 0), Phase("busy", 6, 20, 0)],
    "crash-v1": [Phase("chat", 4, 10, 0), Phase("chat+documents", 6, 10, 1)],
    "crash": [Phase("chat", 4, 10, 0), Phase("chat+documents", 6, 10, 2)],
    "steady": [Phase("steady", 12, 16, 0.7)],
    "goal": [Phase("mixed", 7, 12, 1), Phase("mixed, new goal", 7, 12, 1)],
    "goal2": [Phase("mixed", 6, 8, 1, exact=True), Phase("mixed, new goal", 6, 8, 1, exact=True)],
    "longchat": [Phase("long-chat", 12, 0, 0, 16)],
}


def load(name: str) -> list[dict]:
    with Path("data", name).open() as f:
        return [json.loads(line) for line in f]


def build_schedule(phases: list[Phase], scale: float, seed: int) -> list[dict]:
    """Make the full list of (time, phase, question). Same seed gives the same day."""
    rng = random.Random(seed)
    questions = {"math": load("math.jsonl"), "needle": load("needle.jsonl")}
    if Path("data", "longchat.jsonl").exists():
        questions["longchat"] = load("longchat.jsonl")
    used = {kind: 0 for kind in questions}
    schedule = []
    phase_start = 0.0
    for phase in phases:
        length = phase.minutes * 60 * scale
        for kind, per_min in (("math", phase.math_per_min), ("needle", phase.needle_per_min),
                              ("longchat", phase.long_per_min)):
            if per_min <= 0:
                continue
            if phase.exact:
                times = sorted(phase_start + rng.uniform(0, length)
                               for _ in range(round(per_min * length / 60)))
            else:
                # Poisson arrivals: the gap to the next request is exponentially distributed.
                times, rate = [], per_min / 60
                t = phase_start + rng.expovariate(rate)
                while t < phase_start + length:
                    times.append(t)
                    t += rng.expovariate(rate)
            for t in times:
                question = questions[kind][used[kind] % len(questions[kind])]
                used[kind] += 1
                schedule.append({"at": round(t, 3), "phase": phase.name, "question": question})
        phase_start += length
    schedule.sort(key=lambda item: item["at"])
    return schedule


async def replay(schedule: list[dict], base_url: str, run_dir: Path) -> None:
    """Send each request at its scheduled time, without waiting for earlier ones."""
    t0 = time.time()
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=200)
    with (run_dir / "requests.jsonl").open("a") as out:
        async with httpx.AsyncClient(limits=limits) as client:

            async def one(item: dict) -> None:
                r = await send(client, base_url, item["question"])
                r.update(phase=item["phase"], scheduled=item["at"], t=round(r["start"] - t0, 3))
                out.write(json.dumps(r) + "\n")
                out.flush()  # the agent reads this file while the run is going
                status = f"ERROR {r['error'][:60]}" if r["error"] else f"correct={r['correct']}"
                print(f"{r['t']:7.1f}s {r['phase']:11} {r['id']:11} "
                      f"ttft={r['ttft']} latency={r['latency']} {status}", flush=True)

            tasks = []
            for item in schedule:
                delay = t0 + item["at"] - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(asyncio.create_task(one(item)))
            await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="name of the run folder under runs/")
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="shrink phase lengths for quick tests, for example 0.2")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--scenario", default="day", choices=sorted(SCENARIOS))
    args = parser.parse_args()
    phases = SCENARIOS[args.scenario]

    run_dir = Path("runs", args.run)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "requests.jsonl").exists():
        raise SystemExit(f"{run_dir} already has traffic; never mix two runs in one folder")

    schedule = build_schedule(phases, args.scale, args.seed)
    print(f"{len(schedule)} requests scheduled")

    # For the viewer only. The agent must not read this file.
    meta = {"run": args.run, "scenario": args.scenario, "started": time.time(),
            "scale": args.scale, "seed": args.seed, "phases": []}
    start = 0.0
    for phase in phases:
        length = phase.minutes * 60 * args.scale
        meta["phases"].append({**asdict(phase), "start": start, "end": start + length})
        start += length
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    asyncio.run(replay(schedule, args.base_url, run_dir))


if __name__ == "__main__":
    main()