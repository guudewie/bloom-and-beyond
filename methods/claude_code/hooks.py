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
- CPU: the sandbox-wide counter in /proc/stat (user + nice + system) is read before and after each
  tool call, the main agent's and its subagents' (agent_id). In the sandbox it counts every process, background ones too, so a script left running
  shows up in the calls that overlap it; the run's total is exact. Written to cpu.jsonl.

Settings, from the environment the run sets:
  CC_BUDGET_USD      the run's budget
  CC_LOG             the dir for cpu.jsonl and budget.json (budget.json is written when the hook stops the run)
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

    total = spent()
    if total < budget():
        return {}
    record_budget_stop(total)
    return {"continue": False, "stopReason": f"budget spent: ${total:.4f} of ${budget():.2f}"}


def record_budget_stop(total: float) -> None:
    (log_dir() / "budget.json").write_text(json.dumps({"stopped": now(), "spent_usd": round(total, 6),
                                                       "budget_usd": budget()}))


def at_stop(event: dict) -> dict:
    total = spent()
    if total >= budget():  # the crossing call used no tool: its turn ends the run
        record_budget_stop(total)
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
