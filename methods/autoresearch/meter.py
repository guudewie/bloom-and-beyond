"""What an autoresearch run has spent, from its Claude Code transcripts.

Rules:
- Every model call the agent makes is an `assistant` entry in a transcript under the run's Claude
  config dir (`<config>/projects/**/*.jsonl`, subagents' files included). A call written as several
  entries (one per content block) carries the same message id and usage, so each id counts once,
  also when a resumed session copies earlier entries into a new file.
- Each call is priced by methods/cost.py at T10's prices, per token type with writes by TTL.
- A call the CLI makes outside the transcript, such as auto-compaction's summary, is missing here.
  The CLI's own total (`total_cost_usd` in its last `result` line) covers those; the manifest records
  both, so a difference shows.

Usage:
  uv run python -m methods.autoresearch.meter <claude config dir>
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from methods.cost import call_cost

TOKEN_TYPES = ("input_tokens", "cache_write_1h", "cache_write_5m", "cache_read_input_tokens", "output_tokens")


def calls(config_dir: Path) -> dict[str, dict]:
    """Every model call in the transcripts, by message id: its model and usage."""
    found: dict[str, dict] = {}
    for path in sorted(Path(config_dir).glob("projects/**/*.jsonl")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # a line still being written
            message = entry.get("message") if entry.get("type") == "assistant" else None
            if not isinstance(message, dict) or not message.get("id") or not message.get("usage"):
                continue
            # A message the CLI made up itself (an API error shown as text) has model "<synthetic>".
            if message.get("model") == "<synthetic>":
                continue
            found[message["id"]] = {"model": message["model"], "usage": message["usage"],
                                    "timestamp": entry.get("timestamp")}
    return found


def tokens(usage: dict) -> Counter:
    writes = usage.get("cache_creation") or {}
    write_5m = writes.get("ephemeral_5m_input_tokens", 0)
    write_1h = writes.get("ephemeral_1h_input_tokens", usage.get("cache_creation_input_tokens", 0) - write_5m)
    return Counter({"input_tokens": usage.get("input_tokens", 0), "cache_write_1h": write_1h,
                    "cache_write_5m": write_5m, "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0)})


def spent(config_dir: Path) -> float:
    """USD of every model call in the run's transcripts."""
    return sum(call_cost(call["model"], call["usage"]) for call in calls(config_dir).values())


def summary(config_dir: Path) -> dict:
    """Cost, call count and tokens by type, per model and in total."""
    per_model: dict[str, dict] = {}
    for call in calls(config_dir).values():
        model = per_model.setdefault(call["model"], {"calls": 0, "cost_usd": 0.0, "tokens": Counter()})
        model["calls"] += 1
        model["cost_usd"] += call_cost(call["model"], call["usage"])
        model["tokens"] += tokens(call["usage"])
    for model in per_model.values():
        model["cost_usd"] = round(model["cost_usd"], 6)
        model["tokens"] = {name: model["tokens"][name] for name in TOKEN_TYPES}
    return {"cost_usd": round(sum(m["cost_usd"] for m in per_model.values()), 6),
            "calls": sum(m["calls"] for m in per_model.values()), "models": per_model}


if __name__ == "__main__":
    print(json.dumps(summary(Path(sys.argv[1])), indent=1))
