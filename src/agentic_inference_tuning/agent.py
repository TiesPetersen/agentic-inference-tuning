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

from agentic_inference_tuning import clock, controller, traffic as traffic_mod
from agentic_inference_tuning.value import LONG_PROMPT, SLO_LONG_LATENCY, SLO_SHORT_TTFT

TOOLS = Path("tools.sh").resolve()  # run agent.py from the repo folder

SYSTEM_PROMPT = f"""You are the operator of an LLM inference server (llama.cpp) that serves real users.
Users send requests all day. You do not know in advance what traffic will come.

Your goal: the highest goodput over the whole day. There are two kinds of customers,
told apart by prompt length:
  chat      (prompt < {LONG_PROMPT} tokens):  good if correct AND the first token comes within {SLO_SHORT_TTFT:g} s.
  documents (prompt >= {LONG_PROMPT} tokens): good if correct AND the full answer comes within {SLO_LONG_LATENCY:g} s.
Goodput of a kind = good requests / all requests of that kind.
Score = the mean of the two goodputs: both customers matter equally.
A failed, rejected or late request is not good. The status shows the goodput.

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
- A change restarts the server. In production a second server boots next to the old one,
  so here the day's clock stops while the new server boots. Requests that were running or
  waiting on the old server are sent again to the new one, and the time they already
  waited still counts. So the boot is free, but work in progress is lost.
- The controller tests a new config with one request and rolls back by itself if it fails.
  A config can still fail later under real load. Watch errors, and read the log.
- After a change, wait until enough requests have finished before you judge it.

You are woken up about every minute, and at once when requests fail (an alert).
Each time: look, think, then act or wait.
Keep it short. Explain your reasoning in plain words, as for a colleague who reads along.
Your final reply of each wake-up starts with one line that starts with HEADLINE: and says
in at most 12 plain words what you found and what you did (for example
"HEADLINE: Documents rejected, context too small: switched to 6 x 6144").
End with one line that starts with NOTE: and holds what your future self must remember
(what you changed, what you expect, what to check next). You do not remember anything else.
"""


def notes_of(run: str) -> list[str]:
    """The NOTE line of each wake-up of an earlier run, with its minute of the day."""
    path = Path("runs", run, "notes.jsonl")
    if path.exists():
        return [json.loads(line)["note"] for line in path.read_text().splitlines() if line.strip()]
    notes = []
    for line in Path("runs", run, "agent.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry.get("type") == "text":
            note = [x for x in entry["content"].splitlines() if x.startswith("NOTE:")]
            if note:
                notes.append(f"[wake-up {entry['turn']}] {note[-1]}")
    return notes


def run_turn(run: str, turn: int, minutes: float, notes: list[str], model: str,
             workdir: str, log, messages: list[str] = (), yesterday: list[str] = (),
             day: int = 0, day_minutes: float = 0, alert: str = "") -> str:
    """One wake-up of the agent. Returns its final text."""
    earlier = "\n".join(notes[-5:]) or "(none, this is your first turn)"
    prompt = alert + f"Wake-up {turn}, minute {minutes:.1f} of the day."
    if day_minutes:
        prompt += f" A day lasts {day_minutes:g} minutes."
    if day:
        prompt += f" This is day {day} of your job."
    prompt += "\n"
    if yesterday:
        prompt += ("Your notes from earlier days (same server, same kind of users; "
                   "traffic may differ in details), one per wake-up, with the minute of the day"
                   + (". If they show a pattern by time of day, you may prepare for it before it "
                      "happens." if os.environ.get("NOTES_HINT") else "")
                   + ":\n" + "\n".join(yesterday) + "\n\n")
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


def failures(run_dir: Path) -> int:
    """Number of finished requests with an error so far (for the alert wake-up)."""
    path = run_dir / "requests.jsonl"
    if not path.exists():
        return 0
    return sum(1 for line in path.open() if '"error": null' not in line)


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
    parser.add_argument("--notes-from", action="append", default=[],
                        help="give the agent the notes of this earlier run (repeat: one per day)")
    parser.add_argument("--day", type=int, default=0, help="day number shown to the agent")
    args = parser.parse_args()
    planned = [(float(m.split("|", 1)[0]), m.split("|", 1)[1]) for m in args.message]
    yesterday = []
    for i, earlier_run in enumerate(args.notes_from, start=1):
        yesterday.append(f"--- day {i} ---")
        yesterday += notes_of(earlier_run)
    day_minutes = sum(p.minutes for p in traffic_mod.SCENARIOS[args.scenario]) * args.scale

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
    while clock.read(run_dir) is None and traffic.poll() is None:
        time.sleep(0.2)  # the traffic starts the run clock
    workdir = tempfile.mkdtemp(prefix="agent-")  # empty folder: nothing to read
    notes: list[str] = []
    turn = 0
    seen_failures, last_wake, next_wake = 0, 0.0, args.interval

    with (run_dir / "agent.jsonl").open("a") as log:
        while traffic.poll() is None:
            alert = 0
            while traffic.poll() is None:
                if clock.now(run_dir) >= next_wake:
                    break
                failed = failures(run_dir)
                if failed > seen_failures and clock.now(run_dir) - last_wake >= 10:
                    alert = failed - seen_failures  # wake at once on failed requests
                    break
                time.sleep(0.5)  # wait on the run clock, which stops during restarts
            if traffic.poll() is not None:
                break
            seen_failures = failures(run_dir)
            turn += 1
            minutes = clock.now(run_dir) / 60
            print(f"[{minutes:5.1f} min] wake-up {turn}" + (f" (alert: {alert} failed)" if alert else ""))
            messages = [f"[minute {m:g}] {text}" for m, text in planned if minutes >= m]
            final = run_turn(args.run, turn, minutes, notes, args.model, workdir, log,
                             messages, yesterday, args.day, day_minutes,
                             f"ALERT: {alert} request(s) failed since your last look. "
                             if alert else "")
            last_wake = clock.now(run_dir)
            next_wake = last_wake + args.interval
            note = next((line for line in reversed(final.splitlines())
                         if line.startswith("NOTE:")), final[-300:])
            notes.append(f"[{minutes:.1f} min] {note}")
            with (run_dir / "notes.jsonl").open("a") as f:
                f.write(json.dumps({"minute": round(minutes, 1), "note": notes[-1]}) + "\n")
            print(f"          {note}")

    print("traffic done, stopping the server")
    controller.stop_server(controller.load_state(run_dir)["pid"])


if __name__ == "__main__":
    main()
