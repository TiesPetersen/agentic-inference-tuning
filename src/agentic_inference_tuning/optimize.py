"""Baseline for proof 4: a black-box optimizer (Optuna TPE) tunes the server on live traffic.

Each try: apply a config through the controller (same checks and rollback as the agent),
let traffic run for --window seconds, and measure the work share of the requests that
started after the change and have finished. A config that fails its check scores 0.
After the last try, the best config found is applied and kept until the traffic ends.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import optuna

from agentic_inference_tuning import controller
from agentic_inference_tuning.status import load_records
from agentic_inference_tuning.value import work_share


def measure(run_dir: Path, since: float) -> tuple[float, int]:
    now = time.time()
    done = [r for r in load_records(run_dir)
            if r["start"] >= since and r["start"] + r["latency"] <= now]
    return (work_share(done) or 0.0), len(done)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--scenario", default="steady")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--window", type=float, default=90)
    parser.add_argument("--optuna-seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path("runs", args.run)
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; use a new run name")
    run_dir.mkdir(parents=True)
    print(json.dumps(controller.apply(run_dir, controller.DEFAULT, "start of the day")))
    traffic = subprocess.Popen(
        [sys.executable, "-m", "agentic_inference_tuning.traffic", "--run", args.run,
         "--scenario", args.scenario, "--seed", str(args.seed)],
        stdout=(run_dir / "traffic.log").open("w"), stderr=subprocess.STDOUT)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=args.optuna_seed))
    # Try the default first, as the agent also starts from it.
    study.enqueue_trial(controller.DEFAULT)
    log = (run_dir / "optimizer.jsonl").open("a")
    for i in range(args.trials):
        if traffic.poll() is not None:
            break
        trial = study.ask()
        config = {k: trial.suggest_categorical(k, v) for k, v in controller.ALLOWED.items()}
        started = time.time()
        if i == 0:
            result = {"result": "applied"}  # the default is already running
        else:
            result = controller.apply(run_dir, config, f"optuna try {i + 1}")
        if result["result"] != "applied":
            score, n = 0.0, 0
            if result["result"] != "rejected":
                time.sleep(max(0.0, args.window - (time.time() - started)))
        else:
            applied = time.time()
            time.sleep(max(0.0, args.window - (applied - started)))
            score, n = measure(run_dir, applied + 5)
        study.tell(trial, score)
        entry = {"try": i + 1, "time": time.time(), "config": config,
                 "result": result["result"], "work_share": score, "requests": n}
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(f"try {i + 1}: {result['result']:20} work_share {score:.3f} ({n} req) {config}",
              flush=True)

    best = study.best_params
    print("best:", best, study.best_value, flush=True)
    if traffic.poll() is None:
        controller.apply(run_dir, best, "optuna: keep the best config found")
        traffic.wait()
    controller.stop_server(controller.load_state(run_dir)["pid"])


if __name__ == "__main__":
    main()
