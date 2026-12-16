"""The run clock: it stops while the server restarts.

Assumption (said out loud in the talk): in production a new server boots next to
the old one (blue-green), so the boot itself costs nothing. On one Mac Mini a boot
is real downtime, so the controller pauses the clock while the server stops, starts
and is checked. Finishing the work already on the old server is NOT free: before
the pause, the controller holds new traffic and drains the server while the clock
runs. Held requests count their wait in their latency (traffic.py adds it), so a
restart with a long queue costs time, as it would in production. Every side (agent,
rule script, Optuna) gets the same rule.

State in runs/<run>/clock.json: {"started": wall time of minute 0,
"paused_total": seconds paused so far, "paused_since": wall time or null}.
"""

import json
import time
from pathlib import Path


def _path(run_dir: Path) -> Path:
    return run_dir / "clock.json"


def read(run_dir: Path) -> dict | None:
    path = _path(run_dir)
    return json.loads(path.read_text()) if path.exists() else None


def _write(run_dir: Path, state: dict) -> None:
    tmp = _path(run_dir).with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(_path(run_dir))


def start(run_dir: Path) -> None:
    _write(run_dir, {"started": time.time(), "paused_total": 0.0, "paused_since": None,
                     "pauses": []})


def now(run_dir: Path) -> float:
    """Seconds on the run clock (0 at the start of the traffic)."""
    state = read(run_dir)
    if state is None:
        return 0.0
    paused = state["paused_total"]
    if state["paused_since"] is not None:
        paused += time.time() - state["paused_since"]
    return time.time() - state["started"] - paused


def hold(run_dir: Path, on: bool) -> None:
    """Hold new traffic (clock keeps running) or let it go again."""
    state = read(run_dir)
    if state is None:
        return
    state["held"] = on
    _write(run_dir, state)


def held(run_dir: Path) -> bool:
    state = read(run_dir)
    return bool(state and state.get("held"))


def paused(run_dir: Path) -> bool:
    state = read(run_dir)
    return bool(state and state["paused_since"] is not None)


def pause(run_dir: Path) -> bool:
    """Stop the clock. Returns False if there is no running clock (no traffic yet)."""
    state = read(run_dir)
    if state is None or state["paused_since"] is not None:
        return False
    state["paused_since"] = time.time()
    _write(run_dir, state)
    return True


def resume(run_dir: Path) -> float:
    """Start the clock again. Returns the seconds this pause lasted."""
    state = read(run_dir)
    if state is None or state["paused_since"] is None:
        return 0.0
    lasted = time.time() - state["paused_since"]
    state["paused_total"] += lasted
    state.setdefault("pauses", []).append([state["paused_since"], lasted])
    state["paused_since"] = None
    _write(run_dir, state)
    return lasted


def run_time(state: dict | None, wall: float) -> float:
    """Convert a wall-clock time to the run clock, using the logged pauses."""
    if state is None:
        return wall
    t = wall - state["started"]
    for since, lasted in state.get("pauses", []):
        if wall >= since + lasted:
            t -= lasted
        elif wall > since:
            t -= wall - since
    return t
