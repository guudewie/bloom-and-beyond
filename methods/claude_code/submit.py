"""Score a program of the agent's (summary.py by default), keep a copy of it, and print what it scored.

Rules:
- Scores on Modal with cloud.client.score, the scorer ShinkaEvolve uses, on the run's arm and split
  (CC_ARM, CC_SPLIT: train, or dev to check the wiring). CC_SCORER=local scores on this machine
  with scoring.evaluator, for tests only.
- The agent is told what ShinkaEvolve's model is told about a score: methods/feedback.py.
- Every attempt is saved under submissions/ as <time>-<commit>-<fitness>.py and .json (the full
  result, with the note, the program's path and the scorer's CPU seconds), so it survives later
  edits. The time has microseconds, since subagents may submit at the same moment.
- run.py start saves the starting program the same way before the agent begins (starting: true in
  its .json), as ShinkaEvolve scores its seed first: every agent sees the seed's full score.

Usage, from the run's work dir:
  python -m methods.claude_code.submit --note "what this attempt tried" [--program other.py]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from methods.feedback import feedback_text

def score(program: Path, arm: str, split: str) -> dict:
    if os.environ.get("CC_SCORER") == "local":
        from scoring.evaluator import score as score_here
        return score_here(program, arm, split)
    from cloud.client import score as score_on_modal
    return score_on_modal(program, arm, split)


def git_commit(work: Path) -> str:
    result = subprocess.run(["git", "-C", str(work), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "nogit"


def save(result: dict, program: Path, note: str, work: Path, starting: bool = False) -> Path:
    """Keep a copy of the program and its full result under work/submissions/; returns the copy."""
    commit = git_commit(work)
    submissions = work / "submissions"
    submissions.mkdir(exist_ok=True)
    stem = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S-%f}-{commit}-{result['fitness']:.4f}"
    shutil.copy(work / program, submissions / f"{stem}.py")
    record = {"note": note, "program": str(program), "commit": commit, **({"starting": True} if starting else {}),
              **{k: v for k, v in result.items() if k != "config"}}
    (submissions / f"{stem}.json").write_text(json.dumps(record, indent=1))
    return submissions / f"{stem}.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--note", default="", help="what this attempt tried, in a few words")
    parser.add_argument("--program", type=Path, default=Path("summary.py"))
    args = parser.parse_args()
    arm, split = os.environ["CC_ARM"], os.environ.get("CC_SPLIT", "train")

    result = score(args.program, arm, split)
    print(feedback_text(result))
    saved = save(result, args.program, args.note, Path.cwd())
    print(f"\nsaved as submissions/{saved.name}")


if __name__ == "__main__":
    main()
