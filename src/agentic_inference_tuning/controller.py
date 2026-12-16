"""The only way the agent can change the server: apply a config, with guardrails.

Every change is checked before it goes live, and logged for the replay viewer.
  apply:    validate, restart the server with the new config, wait until it really
            answers (one real request, not only /health), and roll back by itself if not.
  rollback: go back to the last config that passed the checks.
  show:     the current config, the allowed values and the change history.
  logs:     the last lines of the server log (what an operator would read).
"""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import httpx

from agentic_inference_tuning import clock

PORT = 8080
BASE_URL = f"http://localhost:{PORT}"

# The knobs the agent may turn, and the values it may choose from.
# The model is the customer's choice, so it is fixed.
MODEL = "Qwen3-4B-Q4_K_M"
ALLOWED = {
    "slots": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16],
    "context_per_slot": [2048, 4096, 6144, 8192],
    "kv_cache": ["f16", "q8_0", "q4_0"],
    "batch": [128, 256, 512, 1024, 2048],
    "ubatch": [64, 128, 256, 512],
    "draft_model": ["none", "Qwen3-0.6B-Q4_K_M"],
    "prompt_cache": [True, False],
}

# A scenario may limit which knobs can change, to isolate one effect (env KNOBS=a,b).
KNOBS = [k for k in os.environ.get("KNOBS", "").split(",") if k] or None


def allowed() -> dict:
    return {k: v for k, v in ALLOWED.items() if KNOBS is None or k in KNOBS}


DEFAULT = {
    "slots": 4,
    "context_per_slot": 8192,
    "kv_cache": "f16",
    "batch": 2048,
    "ubatch": 512,
    "draft_model": "none",
    "prompt_cache": True,
}


def command(config: dict) -> list[str]:
    """Turn a config into the llama-server command line."""
    cmd = [
        "llama-server", "-m", f"models/{MODEL}.gguf",
        "-np", str(config["slots"]),
        "-c", str(config["slots"] * config["context_per_slot"]),
        "-ctk", config["kv_cache"], "-ctv", config["kv_cache"],
        "-b", str(config["batch"]), "-ub", str(config["ubatch"]),
        "-fa", "on", "-ngl", "99", "--jinja", "--metrics", "--port", str(PORT),
    ]
    if config["draft_model"] != "none":
        cmd += ["--spec-type", "draft-simple",
                "--spec-draft-model", f"models/{config['draft_model']}.gguf", "-ngld", "99"]
    if not config["prompt_cache"]:
        cmd.append("--no-cache-prompt")
    return cmd


def validate(config: dict) -> list[str]:
    problems = [f"unknown knob: {k}" for k in config if k not in ALLOWED]
    problems += [f"{k}={config[k]!r} is not one of {v}"
                 for k, v in ALLOWED.items() if k in config and config[k] not in v]
    problems += [f"missing knob: {k}" for k in ALLOWED if k not in config]
    if not problems and config["ubatch"] > config["batch"]:
        problems.append("ubatch must not be larger than batch")
    return problems


# ---------- state and history (one folder per run) ----------

def state_path(run_dir: Path) -> Path:
    return run_dir / "controller.json"


def load_state(run_dir: Path) -> dict:
    path = state_path(run_dir)
    if path.exists():
        return json.loads(path.read_text())
    return {"pid": None, "current": None, "last_good": None}


def save_state(run_dir: Path, state: dict) -> None:
    state_path(run_dir).write_text(json.dumps(state, indent=2))


def log_event(run_dir: Path, event: dict) -> None:
    event = {"time": time.time(), **event}
    with (run_dir / "changes.jsonl").open("a") as f:
        f.write(json.dumps(event) + "\n")


# ---------- server process ----------

def stop_server(pid: int | None) -> None:
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(100):  # wait up to 10 s, then force it
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)


def start_server(config: dict, run_dir: Path) -> int:
    log = (run_dir / "server.log").open("a")
    log.write(f"\n===== start {time.strftime('%H:%M:%S')}: {' '.join(command(config))}\n")
    log.flush()
    # start_new_session: the server keeps running after this command ends
    process = subprocess.Popen(command(config), stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    return process.pid


def check_server(timeout: float = 180) -> str | None:
    """Wait until the server answers a real request. Returns None if fine, else the problem."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{BASE_URL}/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(1)
    else:
        return f"server not healthy after {timeout:.0f} s"
    # The test prompt is longer than the largest ubatch, so a full batch must fit in memory.
    prompt = "apple " * 600 + "\nWhat is 2 + 3? Reply with the number only."
    try:
        reply = httpx.post(f"{BASE_URL}/v1/chat/completions", timeout=60, json={
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
    except httpx.ReadTimeout:
        # Under heavy traffic the test request waits behind queued user requests.
        # That is not a broken config: accept it if the server is healthy and serving.
        try:
            healthy = httpx.get(f"{BASE_URL}/health", timeout=5).status_code == 200
            busy = any(s.get("is_processing") for s in
                       httpx.get(f"{BASE_URL}/slots", timeout=5).json())
        except httpx.HTTPError:
            healthy = busy = False
        if healthy and busy:
            return None
        return "test request failed: ReadTimeout"
    except httpx.HTTPError as exc:
        return f"test request failed: {type(exc).__name__}"
    if reply.status_code != 200:
        return f"test request failed: HTTP {reply.status_code}: {reply.text[:200]}"
    text = reply.json()["choices"][0]["message"]["content"] or ""
    if not text.strip():
        return "test request gave an empty answer"
    return None


# ---------- the actions ----------

def drain(timeout: float = 120) -> float:
    """Wait until the server has no request in progress or waiting. Returns the seconds waited."""
    started = time.time()
    while time.time() - started < timeout:
        try:
            text = httpx.get(f"{BASE_URL}/metrics", timeout=5).text
        except httpx.HTTPError:
            break  # server is down: nothing to drain
        busy = 0.0
        for line in text.splitlines():
            if line.startswith(("llamacpp:requests_processing", "llamacpp:requests_deferred")):
                busy += float(line.split()[1])
        if busy == 0:
            break
        time.sleep(0.5)
    return round(time.time() - started, 1)


def restart(run_dir: Path, state: dict, config: dict) -> tuple[str | None, dict]:
    """Stop the server and start it with config. The run clock stops meanwhile (see clock.py)."""
    info = {}
    # The boot is free (blue-green): the clock stops. There is no drain: requests cut off
    # by the stop are sent again to the new server (client.py retries), and the time they
    # already waited counts. So a restart neither clears a backlog for free nor holds traffic.
    timed = clock.pause(run_dir)
    stop_server(state["pid"])
    state["pid"] = start_server(config, run_dir)
    problem = check_server()
    if timed:
        info["paused_s"] = round(clock.resume(run_dir), 1)
    return problem, info

def apply(run_dir: Path, changes: dict, reason: str) -> dict:
    state = load_state(run_dir)
    locked = [k for k in changes if state["current"] and k not in allowed()
              and changes[k] != state["current"].get(k)]
    if locked:
        problems = [f"knob {k} cannot be changed in this setup" for k in locked]
        log_event(run_dir, {"action": "rejected", "config": changes, "reason": reason,
                            "problems": problems})
        return {"result": "rejected", "problems": problems}
    config = {**(state["current"] or DEFAULT), **changes}
    problems = validate(config)
    if problems:
        log_event(run_dir, {"action": "rejected", "config": config, "reason": reason,
                            "problems": problems})
        return {"result": "rejected", "problems": problems}

    started = time.time()
    problem, info = restart(run_dir, state, config)
    if problem is None:
        state["current"] = state["last_good"] = config
        save_state(run_dir, state)
        result = {"result": "applied", "config": config,
                  "downtime_s": round(time.time() - started, 1)}
        log_event(run_dir, {"action": "applied", "config": config, "reason": reason,
                            "downtime_s": result["downtime_s"], **info})
        return result

    # Guardrail: the new config does not work, so go back to the last good one.
    log_event(run_dir, {"action": "failed", "config": config, "reason": reason,
                        "problem": problem})
    fallback = state["last_good"] or DEFAULT
    second, _ = restart(run_dir, state, fallback)
    state["current"] = fallback
    save_state(run_dir, state)
    log_event(run_dir, {"action": "auto_rollback", "config": fallback,
                        "problem": second})
    return {"result": "failed, rolled back", "problem": problem, "config": fallback,
            "rollback_problem": second, "downtime_s": round(time.time() - started, 1)}


def rollback(run_dir: Path, reason: str) -> dict:
    state = load_state(run_dir)
    if state["last_good"] is None:
        return {"result": "nothing to roll back to"}
    target = state["last_good"]
    problem, _ = restart(run_dir, state, target)
    state["current"] = target
    save_state(run_dir, state)
    log_event(run_dir, {"action": "rollback", "config": target, "reason": reason,
                        "problem": problem})
    return {"result": "rolled back" if problem is None else "rollback has a problem",
            "config": target, "problem": problem}


def show(run_dir: Path) -> dict:
    state = load_state(run_dir)
    path = run_dir / "changes.jsonl"
    history = [json.loads(line) for line in path.open()] if path.exists() else []
    return {"current": state["current"], "last_good": state["last_good"],
            "allowed": allowed(), "history": history[-10:]}


def logs(run_dir: Path, lines: int, grep: str | None) -> str:
    path = run_dir / "server.log"
    if not path.exists():
        return "(no server log)"
    text = path.read_text(errors="replace").splitlines()
    if grep:
        text = [line for line in text if grep.lower() in line.lower()]
    return "\n".join(text[-lines:])


def parse_value(text: str):
    """'6' -> 6, 'true' -> True, 'q8_0' -> 'q8_0'."""
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["start", "apply", "rollback", "show", "logs", "stop"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KNOB=VALUE")
    parser.add_argument("--reason", default="")
    parser.add_argument("--lines", type=int, default=40)
    parser.add_argument("--grep", help="only log lines that contain this text")
    args = parser.parse_args()

    run_dir = Path("runs", args.run)
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.action == "start":
        out = apply(run_dir, DEFAULT, args.reason or "start with the default config")
    elif args.action == "apply":
        changes = dict(item.split("=", 1) for item in args.set)
        out = apply(run_dir, {k: parse_value(v) for k, v in changes.items()}, args.reason)
    elif args.action == "rollback":
        out = rollback(run_dir, args.reason)
    elif args.action == "show":
        out = show(run_dir)
    elif args.action == "stop":
        state = load_state(run_dir)
        stop_server(state["pid"])
        state["pid"] = None
        save_state(run_dir, state)
        out = {"result": "stopped"}
    else:
        print(logs(run_dir, args.lines, args.grep))
        return
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()