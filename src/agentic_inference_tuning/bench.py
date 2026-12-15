"""Proof 4 (v3): tune offline on a replayed traffic sample, try by try.

A "try" = start the server with a config, replay the same 2.5-minute traffic sample
(scenario "sample", fixed seed), and measure goodput. Both the agent and Optuna get
the same tool and the same number of tries. Nothing runs on live users.

    python -m agentic_inference_tuning.bench agent  --run p4v3-agent-a --tries 10
    python -m agentic_inference_tuning.bench optuna --run p4v3-optuna-a --tries 10
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from agentic_inference_tuning import controller
from agentic_inference_tuning.status import load_records, percentile
from agentic_inference_tuning.value import (LONG_PROMPT, SLO_LONG_LATENCY, SLO_SHORT_TTFT,
                                            goodput, is_long)

SCENARIO = "sample"


def one_try(run_dir: Path, n: int, config: dict, seed: int) -> dict:
    """Run one try and return what an engineer would see after a benchmark."""
    try_dir = run_dir / f"try-{n:02d}"
    try_dir.mkdir(parents=True)
    result = controller.apply(try_dir, config, f"try {n}")
    if result["result"] != "applied":
        log = controller.logs(try_dir, 400, None).splitlines()
        hints = [line for line in log if any(w in line.lower() for w in
                 ("error", "failed", "out of memory", "insufficient"))][-6:]
        controller.stop_server(controller.load_state(try_dir)["pid"])
        return {"try": n, "config": config, "started": False, "goodput_score": 0.0,
                "problem": result.get("problem"), "server_log_errors": hints}
    subprocess.run([sys.executable, "-m", "agentic_inference_tuning.traffic", "--run",
                    str(try_dir.relative_to("runs")), "--scenario", SCENARIO, "--seed", str(seed)],
                   stdout=(try_dir / "traffic.log").open("w"), stderr=subprocess.STDOUT)
    controller.stop_server(controller.load_state(try_dir)["pid"])
    records = load_records(try_dir)
    g = goodput(records)
    out = {"try": n, "config": config, "started": True, "goodput_score": g["score"],
           "goodput": g}
    for name, part in (("chat", [r for r in records if not is_long(r)]),
                       ("documents", [r for r in records if is_long(r)])):
        ok = [r for r in part if not r["error"]]
        out[name] = {
            "requests": len(part), "errors": len(part) - len(ok),
            "correct": sum(r["correct"] for r in part),
            "ttft_p50": percentile([r["ttft"] for r in ok], 0.5),
            "ttft_p95": percentile([r["ttft"] for r in ok], 0.95),
            "latency_p50": percentile([r["latency"] for r in ok], 0.5),
            "latency_p95": percentile([r["latency"] for r in ok], 0.95),
            "error_examples": sorted({r["error"][:120] for r in part if r["error"]})[:2],
        }
    return out


def record(run_dir: Path, entry: dict) -> None:
    with (run_dir / "tries.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"try {entry['try']}: goodput {entry['goodput_score']} {entry['config']}", flush=True)


TASK = """You are tuning an LLM inference server (llama.cpp) before it goes live.
Model: Qwen3-4B (Q4_K_M), fixed. Hardware: one Apple Silicon Mac, 16 GB unified memory.
The expected traffic is a steady mix of two kinds of customers, told apart by prompt length:
  chat      (prompt < {long} tokens, about 16 per minute):  good if correct AND first token within {chat_slo} s.
  documents (prompt >= {long} tokens, about 4,500 tokens, about 1.6 per minute): good if correct
            AND the full answer within {doc_slo} s.
Goodput of a kind = good requests / all requests of that kind. Score = mean of the two.

You have a benchmark: it starts the server with a config, replays the same 2.5-minute sample
of the expected traffic, and reports the goodput and the details. Each try is expensive
(minutes of machine time), and you have {tries} tries in total. Find the config with the
highest score. A config that does not start scores 0 (the report shows the server log errors).

Knobs and allowed values:
{allowed}
The default config is: {default}

Start with one line "HEADLINE: <at most 12 plain words: what you learned and what you try now>".
Then your reasoning in a few plain sentences (as for a colleague), then exactly one
line in this form, with all knobs:
CONFIG: {{"slots": ..., "context_per_slot": ..., "kv_cache": ..., "batch": ..., "ubatch": ..., "draft_model": ..., "prompt_cache": ...}}
"""


def ask_agent(prompt: str, model: str, log_path: Path, n: int) -> tuple[str, dict | None]:
    workdir = tempfile.mkdtemp(prefix="agent-")
    cmd = ["claude", "-p", "--model", model, "--setting-sources", "", "--strict-mcp-config",
           "--disable-slash-commands", "--no-session-persistence", "--tools", "",
           "--output-format", "json", prompt]
    out = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try:
        text = json.loads(out.stdout)["result"]
    except (json.JSONDecodeError, KeyError):
        text = out.stdout[-2000:]
    with log_path.open("a") as f:
        f.write(json.dumps({"try": n, "prompt": prompt, "reply": text}) + "\n")
    line = next((l for l in reversed(text.splitlines()) if l.strip().startswith("CONFIG:")), None)
    if line is None:
        return text, None
    try:
        return text, json.loads(line.split("CONFIG:", 1)[1])
    except json.JSONDecodeError:
        return text, None


def run_agent(run_dir: Path, tries: int, seed: int, model: str) -> None:
    history: list[dict] = []
    for n in range(1, tries + 1):
        prompt = TASK.format(tries=tries, allowed=json.dumps(controller.ALLOWED),
                             default=json.dumps(controller.DEFAULT), long=LONG_PROMPT,
                             chat_slo=f"{SLO_SHORT_TTFT:g}", doc_slo=f"{SLO_LONG_LATENCY:g}")
        prompt += f"\nThis is try {n} of {tries}."
        if history:
            prompt += "\nYour earlier tries and their reports:\n" + "\n".join(
                json.dumps(h) for h in history)
        text, config = ask_agent(prompt, model, run_dir / "agent.jsonl", n)
        if config is None or controller.validate({**controller.DEFAULT, **config}):
            entry = {"try": n, "config": config, "started": False, "goodput_score": 0.0,
                     "problem": "invalid CONFIG line: " + str(controller.validate(
                         {**controller.DEFAULT, **(config or {})}))}
        else:
            entry = one_try(run_dir, n, {**controller.DEFAULT, **config}, seed)
        entry["reasoning"] = text
        record(run_dir, entry)
        history.append({k: v for k, v in entry.items() if k != "reasoning"})


def run_optuna(run_dir: Path, tries: int, seed: int, optuna_seed: int) -> None:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=optuna_seed))
    study.enqueue_trial(controller.DEFAULT)  # start from the default, like an engineer would
    for n in range(1, tries + 1):
        trial = study.ask()
        config = {k: trial.suggest_categorical(k, v) for k, v in controller.ALLOWED.items()}
        if controller.validate(config):
            entry = {"try": n, "config": config, "started": False, "goodput_score": 0.0,
                     "problem": str(controller.validate(config))}
        else:
            entry = one_try(run_dir, n, config, seed)
        study.tell(trial, entry["goodput_score"] or 0.0)
        record(run_dir, entry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("who", choices=["agent", "optuna", "one"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--tries", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7, help="traffic sample seed")
    parser.add_argument("--optuna-seed", type=int, default=0)
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--set", action="append", default=[], metavar="KNOB=VALUE",
                        help="for 'one': the config to measure")
    args = parser.parse_args()
    run_dir = Path("runs", args.run)
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; use a new run name")
    run_dir.mkdir(parents=True)
    if args.who == "agent":
        run_agent(run_dir, args.tries, args.seed, args.model)
    elif args.who == "optuna":
        run_optuna(run_dir, args.tries, args.seed, args.optuna_seed)
    else:
        config = {**controller.DEFAULT, **{k: controller.parse_value(v) for k, v in
                                           (s.split("=", 1) for s in args.set)}}
        record(run_dir, one_try(run_dir, 1, config, args.seed))


if __name__ == "__main__":
    main()
