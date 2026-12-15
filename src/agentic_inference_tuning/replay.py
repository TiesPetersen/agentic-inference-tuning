"""Build the replay viewer: one offline HTML file that replays agent runs next to baselines.

    uv run python -m agentic_inference_tuning.replay

Reads runs/ (requests, changes, agent log, clock), replay/runs.json (which run to show
per side), replay/captions.json and replay/template.html, and writes replay/replay.html
with all data inside, so it works without a network. One run per side: the talk shows
one example per experiment. Times are on the run clock, which stops while the server
restarts (clock.py).
"""

import json
from pathlib import Path

from agentic_inference_tuning import clock
from agentic_inference_tuning.score import load
from agentic_inference_tuning.value import (SLO_LONG_LATENCY, SLO_SHORT_TTFT, good, goodput,
                                            is_long)

RESULT_CHARS = 2500  # tool output kept per call in the reasoning feed
CONFIG = Path("replay/runs.json")


def status_of(r: dict) -> str:
    if r["error"]:
        return "failed"
    if not r["correct"]:
        return "wrong"
    return "good" if good(r) else "slow"


def requests_of(run: str) -> list[list]:
    out = []
    for r in load(run):
        start = r["t"]
        out.append([round(start, 1), round(start + (r["latency"] or 0), 1),
                    "doc" if is_long(r) else "chat", status_of(r), r["ttft"], r["latency"],
                    (r["error"] or "")[:140]])
    return out


def changes_of(run: str, state: dict | None) -> list[dict]:
    path = Path("runs", run, "changes.jsonl")
    if not path.exists():
        return []
    out, before = [], None
    for line in path.read_text().splitlines():
        e = json.loads(line)
        t = clock.run_time(state, e["time"]) if state else 0.0
        out.append({"t": round(max(0.0, t), 1), "action": e["action"], "config": e.get("config"),
                    "before": before, "reason": e.get("reason") or "",
                    "problem": e.get("problem"), "paused": e.get("paused_s")})
        if e["action"] in ("applied", "rollback", "auto_rollback") and e.get("config"):
            before = e["config"]
    return out


def headline(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip().strip("*#").strip()
        if line.upper().startswith("HEADLINE:"):
            return line.split(":", 1)[1].strip().strip("*").strip()
    return None


def log_of(run: str, state: dict | None) -> list[list]:
    path = Path("runs", run, "agent.jsonl")
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e["type"] == "done":
            continue
        text = e["content"]
        if e["type"] == "result" and len(text) > RESULT_CHARS:
            text = text[:RESULT_CHARS] + f"\n... ({len(e['content']) - RESULT_CHARS} more characters)"
        if e["type"] == "call":
            text = text.replace(str(Path.cwd()) + "/", "")
        t = clock.run_time(state, e["time"]) if state else 0.0
        out.append([round(max(0.0, t), 1), e["turn"], e["type"], text])
    return out


def run_data(run: str, captions: dict) -> dict:
    meta = json.loads(Path("runs", run, "meta.json").read_text())
    state = clock.read(Path("runs", run))
    return {"run": run,
            "phases": [{"name": p["name"], "start": p["start"], "end": p["end"]}
                       for p in meta["phases"]],
            "goodput": goodput(load(run)), "requests": requests_of(run),
            "changes": changes_of(run, state), "log": log_of(run, state),
            "captions": sorted([t * 60, text] for t, text in captions.get(run, []))}


def tries_data(run: str) -> dict:
    """Proof 4: the offline tries of one tuner."""
    path = Path("runs", run, "tries.jsonl")
    out = []
    for line in path.read_text().splitlines():
        t = json.loads(line)
        reasoning = t.get("reasoning") or ""
        out.append({"try": t["try"], "config": t["config"], "score": t["goodput_score"] or 0,
                    "started": t["started"], "problem": t.get("problem"),
                    "goodput": t.get("goodput"), "chat": t.get("chat"),
                    "documents": t.get("documents"), "headline": headline(reasoning),
                    "reasoning": reasoning})
    return {"run": run, "tries": out}


def main() -> None:
    captions = json.loads(Path("replay/captions.json").read_text())
    data = []
    for c in json.loads(CONFIG.read_text()):
        load_side = tries_data if c.get("mode") == "tries" else (lambda r: run_data(r, captions))
        data.append({**{k: v for k, v in c.items() if k != "runs"},
                     "data": {who: load_side(run) for who, run in c["runs"].items()}})
    template = Path("replay/template.html").read_text()
    blob = json.dumps({"slo": {"chat": SLO_SHORT_TTFT, "doc": SLO_LONG_LATENCY}, "cmps": data},
                      ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = Path("replay/replay.html")
    out.write_text(template.replace("/*DATA*/null", blob))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
