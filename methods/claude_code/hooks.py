"""Claude Code hooks of a Claude Code run: the budget, the watchdog and the CPU of each tool call.

Rules:
- Budget (the stopping rule both methods share): after every tool call the transcripts are priced
  (meter.py). Once the run has spent its budget, the hook ends the session, so no new model call
  starts. The call that crossed the budget has already finished, and the overshoot is reported.
- Watchdog: when the agent ends its turn while the budget isn't spent, the Stop hook sends it back
  with a neutral message, since a headless session would otherwise end there. The message says only
  that the run goes on and not to stop to report: no strategy, no target score, no budget. A bare
  "keep working" let agents idle through half their budget, ending turn after turn with a summary
  (smoke/cc-mh-07, 08).
- Idle stop: a round is idle when the agent ends its turn without a tool call (its own or a
  subagent's) since its last turn ended. After CC_IDLE_STOP idle rounds in a row the Stop hook lets
  the turn end, which ends the run, and writes idle.json. Unset or 0: no idle stop (runs up to
  smoke/cc-mh-12).
- CPU: the sandbox-wide counter in /proc/stat (user + nice + system) is read before and after each
  tool call, the main agent's and its subagents' (agent_id). In the sandbox it counts every process, background ones too, so a script left running
  shows up in the calls that overlap it; the run's total is exact. Written to cpu.jsonl.

Settings, from the environment the run sets:
  CC_BUDGET_USD      the run's budget
  CC_LOG             the dir for cpu.jsonl, budget.json and idle.json (each written when its rule stops the run)
  CC_IDLE_STOP       idle rounds in a row that end the run; unset or 0: never
  CLAUDE_CONFIG_DIR  where the run's transcripts are
  CC_PROC_STAT       the CPU counter, /proc/stat by default; tests point it at a file

Usage, as a hook command (see run.py's settings):
  python -m methods.claude_code.hooks pre|post|stop
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from methods.claude_code import meter

TICKS_PER_SECOND = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def cpu_seconds() -> float | None:
    """The sandbox's CPU time so far, or None where there's no /proc/stat (a Mac)."""
    try:
        fields = Path(os.environ.get("CC_PROC_STAT", "/proc/stat")).read_text().split("\n", 1)[0].split()
    except OSError:
        return None
    user, nice, system = (int(value) for value in fields[1:4])
    return (user + nice + system) / TICKS_PER_SECOND


def log_dir() -> Path:
    folder = Path(os.environ["CC_LOG"])
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def spent() -> float:
    return meter.spent(Path(os.environ["CLAUDE_CONFIG_DIR"]))


def budget() -> float:
    return float(os.environ["CC_BUDGET_USD"])


def before_tool(event: dict) -> dict:
    pending = log_dir() / "cpu_pending"
    pending.mkdir(exist_ok=True)
    (pending / f"{event.get('tool_use_id', 'unknown')}.json").write_text(
        json.dumps({"cpu": cpu_seconds(), "time": time.time()}))
    return {}


def after_tool(event: dict) -> dict:
    tool_use_id = event.get("tool_use_id", "unknown")
    start_file = log_dir() / "cpu_pending" / f"{tool_use_id}.json"
    start = json.loads(start_file.read_text()) if start_file.exists() else {}
    start_file.unlink(missing_ok=True)
    cpu = cpu_seconds()
    tool_input = event.get("tool_input") or {}
    record = {"timestamp": now(), "tool_use_id": tool_use_id, "tool": event.get("tool_name"),
              # Set when a subagent made the call (the CLI fires tool hooks inside subagents too).
              "agent_id": event.get("agent_id"), "agent_type": event.get("agent_type"),
              "command": tool_input.get("command") if isinstance(tool_input, dict) else None,
              "failed": event.get("hook_event_name") == "PostToolUseFailure",
              "cpu_seconds": None if cpu is None or start.get("cpu") is None else round(cpu - start["cpu"], 2),
              "cpu_total_seconds": cpu,
              "wall_seconds": round(time.time() - start["time"], 2) if "time" in start else None}
    with open(log_dir() / "cpu.jsonl", "a") as log:
        log.write(json.dumps(record) + "\n")
    (log_dir() / "tool_since_stop").touch()

    total = spent()
    if total < budget():
        return {}
    record_budget_stop(total)
    return {"continue": False, "stopReason": f"budget spent: ${total:.4f} of ${budget():.2f}"}


def record_budget_stop(total: float) -> None:
    (log_dir() / "budget.json").write_text(json.dumps({"stopped": now(), "spent_usd": round(total, 6),
                                                       "budget_usd": budget()}))


def count_round() -> None:
    """Count the round that just ended: idle if no tool was called since the last one ended."""
    marker, counter = log_dir() / "tool_since_stop", log_dir() / "idle_rounds"
    count = 0 if marker.exists() else idle_rounds() + 1
    marker.unlink(missing_ok=True)
    counter.write_text(str(count))


def idle_rounds() -> int:
    counter = log_dir() / "idle_rounds"
    return int(counter.read_text()) if counter.exists() else 0


def at_stop(event: dict) -> dict:
    count_round()
    total = spent()
    if total >= budget():  # the crossing call used no tool: its turn ends the run
        record_budget_stop(total)
        return {}
    if idle_rounds() >= int(os.environ.get("CC_IDLE_STOP") or 0) > 0:
        (log_dir() / "idle.json").write_text(json.dumps({"stopped": now(), "idle_rounds": idle_rounds(),
                                                         "spent_usd": round(total, 6), "budget_usd": budget()}))
        return {}
    return {"decision": "block",
            # No dollar figures: an agent told what is left starts rationing it instead of researching.
            "reason": ("The run isn't over: it is ended from outside, and no one reads your messages. Don't "
                       "summarize or report; start your next attempt at a higher score on the task in CLAUDE.md.")}


HANDLERS = {"pre": before_tool, "post": after_tool, "stop": at_stop}


def main() -> None:
    event = json.loads(sys.stdin.read() or "{}")
    print(json.dumps(HANDLERS[sys.argv[1]](event)))


if __name__ == "__main__":
    main()
