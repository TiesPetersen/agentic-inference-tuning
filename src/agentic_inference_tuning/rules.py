"""Baseline: a simple rule script, the kind an ops engineer writes in advance.

Every --every seconds it reads the same status as the agent and applies fixed rules,
at most one change per --cooldown seconds:
  crash:   errors that look like a crash (HTTP 500, compute error, unreachable) -> rollback
  context: requests rejected because they exceed the context -> next larger context per slot
  queue:   requests waiting for 2 checks in a row -> next larger number of slots
  draft:   (only with --draft) draft model on when at most 1 request runs, off when 3 or more
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from agentic_inference_tuning import controller
from agentic_inference_tuning.status import load_records, recent, server_state

BASE_URL = controller.BASE_URL


def next_value(knob: str, current):
    values = controller.ALLOWED[knob]
    i = values.index(current)
    return values[min(i + 1, len(values) - 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--scenario", default="day")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--start", action="append", default=[], metavar="KNOB=VALUE")
    parser.add_argument("--every", type=float, default=15)
    parser.add_argument("--cooldown", type=float, default=60)
    parser.add_argument("--draft", action="store_true", help="also use the draft rule")
    args = parser.parse_args()

    run_dir = Path("runs", args.run)
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; use a new run name")
    run_dir.mkdir(parents=True)
    start = {**controller.DEFAULT, **{k: controller.parse_value(v) for k, v in
                                      (item.split("=", 1) for item in args.start)}}
    print(json.dumps(controller.apply(run_dir, start, "start of the day")))
    traffic = subprocess.Popen(
        [sys.executable, "-m", "agentic_inference_tuning.traffic", "--run", args.run,
         "--scenario", args.scenario, "--seed", str(args.seed)],
        stdout=(run_dir / "traffic.log").open("w"), stderr=subprocess.STDOUT)

    last_change = time.time()
    waiting_checks = 0
    low_load_checks = 0
    while traffic.poll() is None:
        time.sleep(args.every)
        now = time.time()
        # Requests that finished in the last 30 s; the cooldown (60 s) keeps old errors
        # from triggering a second change.
        records = recent(load_records(run_dir), args.every * 2, now)
        server = server_state(BASE_URL)
        config = controller.load_state(run_dir)["current"]
        errors = [r["error"] for r in records if r["error"]]
        waiting_checks = waiting_checks + 1 if server.get("requests_waiting", 0) > 0 else 0
        busy = server.get("requests_processing", 0)
        low_load_checks = low_load_checks + 1 if busy <= 1 else 0
        if now - last_change < args.cooldown:
            continue

        change, reason = None, None
        if "error" in server or any("500" in e or "ompute" in e for e in errors):
            out = controller.rollback(run_dir, "rule: crash -> rollback")
            print(f"[{now:.0f}] rollback: {out['result']}", flush=True)
            last_change = time.time()
            continue
        if any("400" in e and "context" in e.lower() for e in errors):
            change = {"context_per_slot": next_value("context_per_slot",
                                                     config["context_per_slot"])}
            reason = "rule: context errors -> larger context"
        elif waiting_checks >= 2:
            change = {"slots": next_value("slots", config["slots"])}
            reason = "rule: queue -> more slots"
        elif args.draft and config["draft_model"] == "none" and low_load_checks >= 2:
            change = {"draft_model": "Qwen3-0.6B-Q4_K_M"}
            reason = "rule: low load -> draft on"
        elif args.draft and config["draft_model"] != "none" and busy >= 3:
            change = {"draft_model": "none"}
            reason = "rule: high load -> draft off"
        if change and any(config[k] != v for k, v in change.items()):
            out = controller.apply(run_dir, change, reason)
            print(f"[{now:.0f}] {reason}: {out['result']}", flush=True)
            last_change = time.time()
            waiting_checks = low_load_checks = 0

    controller.stop_server(controller.load_state(run_dir)["pid"])


if __name__ == "__main__":
    main()
