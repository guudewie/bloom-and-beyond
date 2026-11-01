"""What the methods call: score(program_path, arm, split) on the deployed cloud/app.py.

Usage, from the repo root:
  uv run python -m cloud.client program.py military_history [--split train]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import modal

APP = "bloom-scoring"


def score(program_path: str | Path, arm: str, split: str = "train") -> dict:
    """The same result as scoring.evaluator.score, plus the CPU of each container.

    A container that dies, usually from going over its memory, gives fitness 0 and container_died.
    """
    source = Path(program_path).read_bytes()
    try:
        if split == "test":
            return modal.Function.from_name(APP, "score_heldout").remote(source, arm)
        return modal.Function.from_name(APP, "score").remote(source, arm, split)
    except modal.exception.InternalFailure as exc:
        return {"arm": arm, "split": split, "fitness": 0.0, "sound": False, "container_died": True,
                "error": f"the scoring container died, probably over its memory: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program")
    parser.add_argument("arm")
    parser.add_argument("--split", default="train", choices=("train", "test", "dev"))
    args = parser.parse_args()
    result = score(args.program, args.arm, args.split)
    print(json.dumps({key: value for key, value in result.items() if key not in ("cells", "config")}, indent=1))


if __name__ == "__main__":
    main()
