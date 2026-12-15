"""Run one day with an agent in charge of the server.

Starts the server (default config) and the traffic, then wakes the agent every
--interval seconds. The agent is a bare Claude CLI: no memory files, skills or
connectors, and one tool: tools.sh (status and controller, for this run only).
It runs in an empty folder, so it cannot read the hidden files of the run.

Everything the agent says and does is written to runs/<run>/agent.jsonl.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agentic_inference_tuning import controller

TOOLS = Path("tools.sh").resolve()  # run agent.py from the repo folder

SYSTEM_PROMPT = f"""You are the operator of an LLM inference server (llama.cpp) that serves real users.
Users send requests all day. You do not know in advance what traffic will come.

Your goal: deliver as much useful work as possible over the whole day.
Every request has an unavoidable time: what an empty server with the default config
needs for it. A correct request delivers that many seconds of work, reduced by how
much slower it was:
  work  = unavoidable time x value
  value = correct x (unavoidable time / actual time), at most 1
So long requests count more than short ones, and a wrong or failed request delivers
nothing. The status shows work_share: work delivered / most work possible.

The quality rule (a hard rule, more important than speed):
  quality_loss_vs_reference <= 0.05, judged over a 300 s window.
It compares your answers with those of the default config on the same questions.
If you break it, undo the change that is the likely cause.

Model: Qwen3-4B (Q4_K_M), the customer's choice. You cannot change it.
Hardware: one Apple Silicon Mac with 16 GB of memory, shared by the model and its caches.

Your only tool is this script (run it with Bash):
  {TOOLS} status [--window SECONDS] [--requests N]
      numbers over requests that finished in the last SECONDS (default 60),
      the server counters, and optionally the last N requests one by one.
  {TOOLS} controller show
      current config, allowed values, last changes.
  {TOOLS} controller apply --set KNOB=VALUE [--set KNOB=VALUE ...] --reason "why"
      restart the server with these knobs changed. Knobs you do not name keep their value.
  {TOOLS} controller rollback --reason "why"
      go back to the last config that passed the checks.
  {TOOLS} controller logs [--lines N] [--grep TEXT]
      the server log.

How changes work:
- A change restarts the server: a few seconds of downtime, and requests in progress fail.
  A failed change costs 20-30 s. So every change has a price. Do not change without a reason.
- The controller tests a new config with one request and rolls back by itself if it fails.
  A config can still fail later under real load. Watch errors, and read the log.
- After a change, wait until enough requests have finished before you judge it.

You are woken up about every minute. Each time: look, think, then act or wait.
Keep it short. Explain your reasoning in plain words, as for a colleague who reads along.
End with one line that starts with NOTE: and holds what your future self must remember
(what you changed, what you expect, what to check next). You do not remember anything else.
"""


def notes_of(run: str) -> list[str]:
    """The NOTE line of each wake-up of an earlier run (for case 9: notes from yesterday)."""
    notes = []
    for line in Path("runs", run, "agent.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry.get("type") == "text":
            note = [x for x in entry["content"].splitlines() if x.startswith("NOTE:")]
            if note:
                notes.append(f"[wake-up {entry['turn']}] {note[-1]}")
    return notes


def run_turn(run: str, turn: int, minutes: float, notes: list[str], model: str,
             workdir: str, log, messages: list[str] = (), yesterday: list[str] = ()) -> str:
    """One wake-up of the agent. Returns its final text."""
    earlier = "\n".join(notes[-5:]) or "(none, this is your first turn)"
    prompt = f"Wake-up {turn}, {minutes:.1f} minutes after the start of your shift.\n"
    if yesterday:
        prompt += ("Your notes from yesterday's shift (same server, same kind of users; "
                   "traffic may differ in details), one per wake-up:\n"
                   + "\n".join(yesterday) + "\n\n")
    if messages:
        prompt += ("Messages from the product team (they change your goal; they override "
                   "the goal in your instructions where they differ):\n"
                   + "\n".join(messages) + "\n\n")
    prompt += f"Your notes from earlier wake-ups:\n{earlier}"
    cmd = ["claude", "-p", "--model", model, "--setting-sources", "", "--strict-mcp-config",
           "--disable-slash-commands", "--no-session-persistence",
           "--tools", "Bash", "--permission-mode", "dontAsk",
           "--allowedTools", f"Bash({TOOLS}:*)",
           "--system-prompt", SYSTEM_PROMPT,
           "--output-format", "stream-json", "--verbose", prompt]
    env = {**os.environ, "AGENT_RUN": run}
    final = ""

    def write(kind: str, content) -> None:
        log.write(json.dumps({"turn": turn, "time": time.time(), "type": kind,
                              "content": content}) + "\n")
        log.flush()

    write("wake", prompt)
    process = subprocess.Popen(cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in process.stdout:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "assistant":
            for part in event["message"]["content"]:
                if part["type"] == "text":
                    write("text", part["text"])
                    final = part["text"]
                elif part["type"] == "tool_use":
                    write("call", part["input"].get("command", ""))
        elif event.get("type") == "user":
            for part in event["message"]["content"]:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    content = part["content"]
                    if isinstance(content, list):
                        content = "\n".join(c.get("text", "") for c in content)
                    write("result", content)
        elif event.get("type") == "result":
            write("done", {"seconds": round(event.get("duration_ms", 0) / 1000, 1),
                           "error": event.get("is_error", False)})
    process.wait()
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--interval", type=float, default=60, help="seconds between wake-ups")
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--scale", type=float, default=1.0, help="passed on to the traffic")
    parser.add_argument("--scenario", default="day", help="passed on to the traffic")
    parser.add_argument("--seed", type=int, default=7, help="passed on to the traffic")
    parser.add_argument("--start", action="append", default=[], metavar="KNOB=VALUE",
                        help="start config, changes from the default")
    parser.add_argument("--message", action="append", default=[], metavar="MIN|TEXT",
                        help="a message from the product team, shown from minute MIN on")
    parser.add_argument("--notes-from", help="give the agent the notes of this earlier run")
    args = parser.parse_args()
    planned = [(float(m.split("|", 1)[0]), m.split("|", 1)[1]) for m in args.message]
    yesterday = notes_of(args.notes_from) if args.notes_from else []

    run_dir = Path("runs", args.run)
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; use a new run name")
    run_dir.mkdir(parents=True)

    print("starting the server with the default config ...")
    start = {**controller.DEFAULT, **{k: controller.parse_value(v) for k, v in
                                      (item.split("=", 1) for item in args.start)}}
    print(json.dumps(controller.apply(run_dir, start, "start of the day")))

    traffic = subprocess.Popen(
        [sys.executable, "-m", "agentic_inference_tuning.traffic", "--run", args.run,
         "--scale", str(args.scale), "--scenario", args.scenario, "--seed", str(args.seed)],
        stdout=(run_dir / "traffic.log").open("w"), stderr=subprocess.STDOUT)
    started = time.time()
    workdir = tempfile.mkdtemp(prefix="agent-")  # empty folder: nothing to read
    notes: list[str] = []
    turn = 0

    with (run_dir / "agent.jsonl").open("a") as log:
        while traffic.poll() is None:
            time.sleep(max(0.0, started + turn * args.interval + args.interval - time.time()))
            if traffic.poll() is not None:
                break
            turn += 1
            minutes = (time.time() - started) / 60
            print(f"[{minutes:5.1f} min] wake-up {turn}")
            messages = [f"[minute {m:g}] {text}" for m, text in planned if minutes >= m]
            final = run_turn(args.run, turn, minutes, notes, args.model, workdir, log,
                             messages, yesterday)
            note = next((line for line in reversed(final.splitlines())
                         if line.startswith("NOTE:")), final[-300:])
            notes.append(f"[{minutes:.1f} min] {note}")
            print(f"          {note}")

    print("traffic done, stopping the server")
    controller.stop_server(controller.load_state(run_dir)["pid"])


if __name__ == "__main__":
    main()
