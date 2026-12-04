"""Tune ribbon_filter.py on each arm's training partitions and queries, then score it held-out.

The grid, per arm: the stop-list thresholds of grid_search.py (0.5, 0.7, 0.8, 0.9, 0.95, 0.99) at
n = 4, the n-gram length every arm's tuned seed uses. Nothing else is tuned: the filter takes all
the bytes the stop-list leaves free and sizes its two parts for each partition.

The winner is the sound setting with the highest fitness, the earlier one on a tie. Each setting's
score is appended to baselines/ribbon_scores/<arm>.jsonl as soon as it is known and a setting
already there is skipped. The winner goes to baselines/ribbon_tuned.json and is then scored on the
arm's held-out partitions and test queries, into baselines/heldout/<arm>-ribbon.json.

Scores come from scoring.evaluator on this machine, not from Modal. Pruning does not depend on the
machine; CPU times do, so they are not comparable with the Modal scores of the other programs.

Usage, from the repo root:
  uv run python -m baselines.ribbon_search [arm ...]
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from baselines.grid_search import THRESHOLDS, TRAINING_PARTITIONS

HERE = Path(__file__).parent
SCORES = HERE / "ribbon_scores"
WINNERS = HERE / "ribbon_tuned.json"
HELDOUT = HERE / "heldout"


def program_source(arm: str, threshold: float) -> str:
    """The source of the program for this setting, with its constants filled in."""
    source = (HERE / "ribbon_filter.py").read_text()
    for name, value in {"PARTITIONS": TRAINING_PARTITIONS[arm], "THRESHOLD": threshold}.items():
        source, found = re.subn(rf"^{name} = .*$", f"{name} = {value!r}", source, flags=re.M)
        if found != 1:
            raise ValueError(f"ribbon_filter.py must define {name} exactly once")
    return source


def score_setting(threshold: float, arm: str, split: str = "train") -> dict:
    from scoring.evaluator import score
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "program.py"
        path.write_text(program_source(arm, threshold))
        return {"threshold": threshold, **score(path, arm, split)}


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def search_arm(arm: str) -> None:
    SCORES.mkdir(exist_ok=True)
    log = SCORES / f"{arm}.jsonl"
    results = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    finished = {r["threshold"] for r in results}
    with log.open("a") as out:
        for threshold in THRESHOLDS:
            if threshold not in finished:
                results.append(score_setting(threshold, arm))
                out.write(json.dumps(results[-1]) + "\n")
                out.flush()
                print(arm, threshold, results[-1]["fitness"], results[-1]["sound"], flush=True)

    sound = [r for r in results if r["sound"]]
    if not sound:
        raise ValueError(f"{arm}: no sound setting")
    winner = max(sound, key=lambda r: r["fitness"])
    tuned = json.loads(WINNERS.read_text()) if WINNERS.exists() else {}
    tuned[arm] = {"threshold": winner["threshold"], "fitness": winner["fitness"]}
    write_json(WINNERS, tuned)

    out = HELDOUT / f"{arm}-ribbon.json"
    if not out.exists():
        result = score_setting(winner["threshold"], arm, "test")
        write_json(out, {"training_fitness": winner["fitness"], "scored_on_machine": "local", **result})
        print(arm, "held-out", result["fitness"], result["sound"], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or sorted(TRAINING_PARTITIONS):
        search_arm(name)
