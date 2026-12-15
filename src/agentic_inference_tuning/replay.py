"""Build the replay viewer: one offline HTML file that replays agent runs next to baselines.

    uv run python -m agentic_inference_tuning.replay

Reads runs/ (requests, changes, agent log), replay/captions.json and replay/template.html,
and writes replay/replay.html with all data inside, so it works without a network.
"""

import json
from pathlib import Path

from agentic_inference_tuning.score import load
from agentic_inference_tuning.value import speed_factor, unavoidable_time, work, work_share

SEEDS = (7, 11, 13)
RESULT_CHARS = 2500  # tool output kept per call in the reasoning feed

# Each comparison: the agent run and the baselines, per seed.
COMPARISONS = [
    {"id": "p1", "title": "Proof 1: traffic changes", "story":
     "Busy chat for 6 minutes, then long documents. No fixed config is good at both.",
     "sides": {"agent": "Agent", "many": "Fixed: many slots (8 × 4096)",
               "default": "Fixed: default (4 × 8192)", "rules": "Rule script"},
     "lane": "many",
     "runs": lambda who, s: f"p1v2-{who}-s{s}", "seeds": SEEDS},
    {"id": "p2", "title": "Proof 2: the server crashes", "story":
     "A config that runs out of GPU memory once long documents arrive.",
     "sides": {"agent": "Agent", "fixed": "Fixed config", "rules": "Rule script"},
     "lane": "fixed",
     "runs": lambda who, s: ({7: f"p2b-{who}", 11: f"p2-{who}-s11", 13: f"p2-{who}-s13"}[s]
                             if not (who == "rules" and s == 7) else "p2-rules-s7"),
     "seeds": SEEDS},
    {"id": "p4", "title": "Proof 4: agent vs optimizer", "story":
     "Steady mixed traffic. Optuna tries 6 configs for 90 s each; the agent reads the logs.",
     "sides": {"agent": "Agent", "optuna": "Optuna (6 tries × 90 s)"},
     "lane": "optuna",
     "runs": lambda who, s: f"p4-{who}" if s == 7 else f"p4-{who}-s{s}", "seeds": SEEDS},
    {"id": "c9", "title": "Case 9: notes from yesterday", "story":
     "The same traffic as proof 1. One agent starts with its own notes from the seed 7 run.",
     "sides": {"notes": "Agent with notes", "agent": "Agent without notes"},
     "lane": "agent", "main": "notes",
     "runs": lambda who, s: f"p1v2-{who}-s{s}", "seeds": (11, 13)},
]


def requests_of(run: str, t0: float) -> list[list]:
    out = []
    for r in load(run):
        start = r["start"] - t0
        end = start + (r["latency"] or 0)
        out.append([round(start, 1), round(end, 1), "doc" if r["kind"] == "needle" else "chat",
                    1 if r["error"] else 0, round(work(r), 2), round(unavoidable_time(r), 2),
                    speed_factor(r), r["ttft"]])
    return out


def changes_of(run: str, t0: float) -> list[dict]:
    path = Path("runs", run, "changes.jsonl")
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        e = json.loads(line)
        out.append({"t": round(e["time"] - t0, 1), "action": e["action"], "config": e.get("config"),
                    "reason": e.get("reason") or "", "problem": e.get("problem"),
                    "downtime": e.get("downtime_s")})
    return out


def log_of(run: str, t0: float) -> list[list]:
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
        out.append([round(e["time"] - t0, 1), e["turn"], e["type"], text])
    return out


def run_data(run: str, captions: dict) -> dict:
    meta = json.loads(Path("runs", run, "meta.json").read_text())
    t0 = meta["started"]
    reqs = requests_of(run, t0)
    caps = [[t * 60, text, "agent"] for t, text in captions.get(run, [])]
    for t, text in captions["narrator"].get(run, []):
        if t == "first_error":
            t = min(r[1] for r in reqs if r[3]) / 60
        caps.append([round(t * 60, 1), text, "narrator"])
    return {"run": run, "seed": meta["seed"],
            "phases": [{"name": p["name"], "start": p["start"], "end": p["end"]} for p in meta["phases"]],
            "share": round(100 * (work_share(load(run)) or 0), 1),
            "requests": reqs, "changes": changes_of(run, t0), "log": log_of(run, t0),
            "captions": sorted(caps)}


def main() -> None:
    captions = json.loads(Path("replay/captions.json").read_text())
    data = []
    for c in COMPARISONS:
        seeds = {}
        for s in c["seeds"]:
            seeds[s] = {who: run_data(c["runs"](who, s), captions) for who in c["sides"]}
        data.append({"id": c["id"], "title": c["title"], "story": c["story"], "sides": c["sides"],
                     "main": c.get("main", "agent"), "lane": c["lane"], "seeds": seeds})
    template = Path("replay/template.html").read_text()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = Path("replay/replay.html")
    out.write_text(template.replace("/*DATA*/null", blob))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
