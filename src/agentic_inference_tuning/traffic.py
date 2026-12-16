"""Replay a day of traffic: phases with arrival rates, sent open-loop."""

import argparse
import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from agentic_inference_tuning import clock
from agentic_inference_tuning.client import send


@dataclass(frozen=True)
class Phase:
    name: str
    minutes: float
    math_per_min: float    # short requests per minute
    needle_per_min: float  # long requests per minute
    long_per_min: float = 0  # chat with a long shared prompt, per minute
    exact: bool = False      # same number of requests on every seed; only the times are random
    long_docs: bool = False  # documents of about 7,000 tokens (data/needle-long.jsonl)
    even: bool = False       # evenly spaced arrivals (one every 60/per_min seconds), no randomness
    doc_at: tuple = ()       # fixed document arrival times, in seconds after the phase start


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
    # 15 Dec probes for proof 1 v3: one phase each, to find a sharp conflict.
    "probe-chat24": [Phase("chat", 4, 24, 0, exact=True)],
    "probe-chat30": [Phase("chat", 4, 30, 0, exact=True)],
    "probe-docs2": [Phase("documents", 4, 0, 2, exact=True)],
    "probe-chat36": [Phase("chat", 4, 36, 0, exact=True)],
    "probe-chat44": [Phase("chat", 4, 44, 0, exact=True)],
    "probe-long1": [Phase("documents", 4, 0, 1, exact=True, long_docs=True)],
    # Proof 1 v3: busy chat, then long documents (about 7,000 tokens) that need 8,192 context.
    "p1v3": [Phase("chat", 6, 36, 0, exact=True),
             Phase("documents", 6, 0, 1, exact=True, long_docs=True)],
    "p1v3-docfirst": [Phase("documents", 6, 0, 1, exact=True, long_docs=True),
                      Phase("chat", 6, 36, 0, exact=True)],
    # Proof 4 v3: a fixed 2.5-minute sample of a steady mixed day, replayed for every try.
    # Proof 1 / notes v5: the day starts in the chat config; long documents arrive evenly.
    "p1v5": [Phase("chat", 6, 36, 0, exact=True),
             Phase("documents", 6, 0, 1, exact=True, long_docs=True, even=True)],
    # Notes experiment: a batch of two long documents at 6:15 and 6:25, then one per minute.
    "notes": [Phase("chat", 6, 36, 0, exact=True),
              Phase("documents", 6, 0, 1, exact=True, long_docs=True,
                    doc_at=(15, 25, 90, 150, 210, 270))],
    # Notes v2: chat, then a quiet minute (lunch), then a batch of two long documents at 7:00
    # and 7:10, then one per minute. An agent that remembers can switch in the quiet minute.
    "notes2": [Phase("chat", 6, 36, 0, exact=True),
               Phase("quiet", 1, 0, 0),
               Phase("documents", 5, 0, 1, exact=True, long_docs=True,
                     doc_at=(0, 10, 60, 120, 180, 240))],
    "sample": [Phase("mixed", 2.5, 16, 1.6, exact=True)],
}


def load(name: str) -> list[dict]:
    with Path("data", name).open() as f:
        return [json.loads(line) for line in f]


def build_schedule(phases: list[Phase], scale: float, seed: int) -> list[dict]:
    """Make the full list of (time, phase, question). Same seed gives the same day."""
    rng = random.Random(seed)
    questions = {"math": load("math.jsonl"), "needle": load("needle.jsonl")}
    if Path("data", "needle-long.jsonl").exists():
        questions["needlelong"] = load("needle-long.jsonl")
    if Path("data", "longchat.jsonl").exists():
        questions["longchat"] = load("longchat.jsonl")
    used = {kind: 0 for kind in questions}  # set after all question sets are loaded
    schedule = []
    phase_start = 0.0
    for phase in phases:
        length = phase.minutes * 60 * scale
        for kind, per_min in (("math", phase.math_per_min), ("needle", phase.needle_per_min),
                              ("longchat", phase.long_per_min)):
            if per_min <= 0:
                continue
            if kind == "needle" and phase.doc_at:
                times = [phase_start + x for x in phase.doc_at]
            elif phase.even:
                n = round(per_min * length / 60)
                times = [phase_start + (i + 0.5) * length / n for i in range(n)]
            elif phase.exact:
                times = sorted(phase_start + rng.uniform(0, length)
                               for _ in range(round(per_min * length / 60)))
            else:
                # Poisson arrivals: the gap to the next request is exponentially distributed.
                times, rate = [], per_min / 60
                t = phase_start + rng.expovariate(rate)
                while t < phase_start + length:
                    times.append(t)
                    t += rng.expovariate(rate)
            if kind == "needle" and phase.long_docs:
                kind = "needlelong"
            for t in times:
                question = questions[kind][used[kind] % len(questions[kind])]
                used[kind] += 1
                schedule.append({"at": round(t, 3), "phase": phase.name, "question": question})
        phase_start += length
    schedule.sort(key=lambda item: item["at"])
    return schedule


async def replay(schedule: list[dict], base_url: str, run_dir: Path) -> None:
    """Send each request at its scheduled time on the run clock, without waiting for earlier ones.

    The run clock stops while the server restarts (see clock.py), so no request is sent then.
    """
    clock.start(run_dir)
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=200)
    with (run_dir / "requests.jsonl").open("a") as out:
        async with httpx.AsyncClient(limits=limits) as client:

            async def one(item: dict) -> None:
                t = clock.now(run_dir)
                async def gate() -> None:
                    while clock.paused(run_dir):
                        await asyncio.sleep(0.2)

                r = await send(client, base_url, item["question"], gate)
                # Seconds the clock stood still during this request (a server boot) do not count.
                frozen = r["latency"] - (clock.now(run_dir) - t)
                if frozen > 0.5:
                    for k in ("ttft", "latency"):
                        if r.get(k) is not None:
                            r[k] = round(max(0.0, r[k] - frozen), 3)
                    r["frozen"] = round(frozen, 3)
                # Time held back during a restart drain counts as waiting time for the user.
                wait = max(0.0, t - item["at"])
                if wait > 0.5:
                    for k in ("ttft", "latency"):
                        if r.get(k) is not None:
                            r[k] = round(r[k] + wait, 3)
                r.update(phase=item["phase"], scheduled=item["at"], t=round(item["at"], 3),
                         wait=round(wait, 3))
                out.write(json.dumps(r) + "\n")
                out.flush()  # the agent reads this file while the run is going
                status = f"ERROR {r['error'][:60]}" if r["error"] else f"correct={r['correct']}"
                print(f"{r['t']:7.1f}s {r['phase']:11} {r['id']:11} "
                      f"ttft={r['ttft']} latency={r['latency']} {status}", flush=True)

            tasks = []
            for item in schedule:
                while True:
                    delay = item["at"] - clock.now(run_dir)
                    if delay <= 0 and not clock.paused(run_dir) and not clock.held(run_dir):
                        break
                    await asyncio.sleep(min(max(delay, 0.05), 0.5))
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