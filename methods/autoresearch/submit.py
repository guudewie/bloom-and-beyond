"""Score the agent's summary.py, keep a copy of it, and print what it scored and a row for results.tsv.

Rules:
- Scores on Modal with cloud.client.score, the scorer ShinkaEvolve uses, on the run's arm and split
  (AR_ARM, AR_SPLIT: train, or dev to check the wiring). AR_SCORER=local scores on this machine
  with scoring.evaluator, for tests only.
- The agent is told what ShinkaEvolve's model is told about a score: methods/feedback.py.
- Every attempt is saved under submissions/ as <time>-<commit>-<fitness>.py and .json (the full
  result, with the note and the scorer's CPU seconds), so it survives a later `git restore`.
- The agent appends the printed row to results.tsv itself, after deciding keep or discard.

Usage, from the run's work dir:
  python -m methods.autoresearch.submit --note "what this attempt tried"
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

HEADER = "commit\tscore\tpruned\tviolations\tstatus\tdescription\n"


def score(program: Path, arm: str, split: str) -> dict:
    if os.environ.get("AR_SCORER") == "local":
        from scoring.evaluator import score as score_here
        return score_here(program, arm, split)
    from cloud.client import score as score_on_modal
    return score_on_modal(program, arm, split)


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "nogit"


def status(result: dict) -> str:
    if result.get("error"):
        return "crash"
    return "?" if result.get("fitness") else "invalid"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--note", default="", help="what this attempt tried, in a few words")
    parser.add_argument("--program", type=Path, default=Path("summary.py"))
    args = parser.parse_args()
    arm, split = os.environ["AR_ARM"], os.environ.get("AR_SPLIT", "train")

    result = score(args.program, arm, split)
    print(feedback_text(result))

    violations = (result.get("violations") or 0) + (result.get("probe_violations") or 0)
    commit = git_commit()
    submissions = Path("submissions")
    submissions.mkdir(exist_ok=True)
    stem = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{commit}-{result['fitness']:.4f}"
    shutil.copy(args.program, submissions / f"{stem}.py")
    record = {"note": args.note, "commit": commit, **{k: v for k, v in result.items() if k != "config"}}
    (submissions / f"{stem}.json").write_text(json.dumps(record, indent=1))

    log = Path("results.tsv")
    if not log.exists():
        log.write_text(HEADER)
    row = "\t".join([commit, f"{result['fitness']:.4f}", f"{result.get('pruning_ratio') or 0.0:.4f}",
                     str(violations), status(result), (args.note or "(no description)").replace("\t", " ")])
    print(f"\nsaved as submissions/{stem}.py")
    print(f"row for results.tsv (replace ? with keep or discard):\n{row}")


if __name__ == "__main__":
    main()
