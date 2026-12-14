"""Run a scenario with one fixed config (a baseline): no agent, no changes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from agentic_inference_tuning import controller


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--scenario", default="day")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--set", action="append", default=[], metavar="KNOB=VALUE")
    args = parser.parse_args()

    run_dir = Path("runs", args.run)
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; use a new run name")
    run_dir.mkdir(parents=True)
    config = {**controller.DEFAULT, **{k: controller.parse_value(v) for k, v in
                                       (item.split("=", 1) for item in args.set)}}
    result = controller.apply(run_dir, config, "fixed baseline")
    print(json.dumps(result))
    if result["result"] != "applied":
        raise SystemExit("config failed its start check")
    subprocess.run([sys.executable, "-m", "agentic_inference_tuning.traffic", "--run", args.run,
                    "--scenario", args.scenario, "--seed", str(args.seed)],
                   stdout=(run_dir / "traffic.log").open("w"), stderr=subprocess.STDOUT)
    controller.stop_server(controller.load_state(run_dir)["pid"])


if __name__ == "__main__":
    main()
