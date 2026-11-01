"""Tune the Bloom filter on each arm's training partitions and training queries.

The grid:
- bloom_filter.py: n = 2..6, k = 1..4 hash functions.
- stoplist_filter.py: n = 3..6, k = 1..3, thresholds 0.5, 0.7, 0.8, 0.9, 0.95 and 0.99. In
  the pilot, the best score fell steadily below 0.7, so the grid stops at 0.5.
- The filter's size is not tuned: it takes all the bytes the stop-list leaves free.

The winner is the sound setting with the highest fitness. An exact tie goes to the setting
earlier in the grid, so no stop-list before a stop-list.

Each setting's score is appended to baselines/grid_scores/<arm>.jsonl as soon as it is
known, and a setting already there is skipped, so a stopped search can be resumed. The
winners go to baselines/tuned.json, and seed_source(arm) gives an arm's seed. As a check,
the winner is scored again in a fresh call and must get the same fitness.

Needs T5's scorer: score(program_path, arm, split) returning a dict with `fitness` (a share
of the pruning potential, from 0 to 1) and `sound`. Only score_with_t5() depends on it.

Usage, from the repo root:
  uv run python -m baselines.grid_search [arm ...]
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
TUNED = HERE / "tuned.json"
SCORES = HERE / "grid_scores"
TRAINING_PARTITIONS = {"military_history": 6_926, "wikipedia": 6_926, "code": 9_423, "python": 9_423}
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)


def program_source(arm: str, n: int, k: int, threshold: float | None) -> str:
    """The source of the program for this setting, with its constants filled in."""
    if threshold is None:
        file, constants = "bloom_filter.py", {"N": n, "K": k}
    else:
        file = "stoplist_filter.py"
        constants = {"N": n, "K": k, "THRESHOLD": threshold, "PARTITIONS": TRAINING_PARTITIONS[arm]}
    source = (HERE / file).read_text()
    for name, value in constants.items():
        source, found = re.subn(rf"^{name} = .*$", f"{name} = {value!r}", source, flags=re.M)
        if found != 1:
            raise ValueError(f"{file} must define {name} exactly once")
    return source


def seed_source(arm: str) -> str:
    """The program a search on this arm starts from."""
    tuned = json.loads(TUNED.read_text())[arm]
    return program_source(arm, tuned["n"], tuned["k"], tuned["threshold"])


def grid() -> list:
    """Every setting, as (n, k, threshold)."""
    plain = [(n, k, None) for n in range(2, 7) for k in range(1, 5)]
    stop_list = [(n, k, t) for n in range(3, 7) for k in range(1, 4) for t in THRESHOLDS]
    return plain + stop_list


def select(results: list) -> dict:
    """The sound setting with the highest fitness."""
    sound = [r for r in results if r["sound"]]
    if not sound:
        raise ValueError("no sound setting")
    return max(sound, key=lambda r: r["fitness"])


def on_edge(r: dict) -> bool:
    """Whether the winner sits on the grid's edge, so that the grid may be too small."""
    return r["n"] in (2, 6) or r["k"] == (3 if r["threshold"] else 4) or r["threshold"] in (0.5, 0.99)


def score_setting(setting: tuple, arm: str, score) -> dict:
    """One setting's scores, from a temporary copy of its program."""
    n, k, threshold = setting
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "program.py"
        path.write_text(program_source(arm, n, k, threshold))
        return {"n": n, "k": k, "threshold": threshold, **score(path, arm)}


def search_arm(arm: str, score, scores: Path = SCORES) -> dict:
    """Score the settings not yet in the arm's log, then pick and re-score the winner."""
    scores.mkdir(exist_ok=True)
    log = scores / f"{arm}.jsonl"
    results = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    finished = {(r["n"], r["k"], r["threshold"]) for r in results}
    with log.open("a") as out:
        for setting in grid():
            if setting not in finished:
                results.append(score_setting(setting, arm, score))
                out.write(json.dumps(results[-1]) + "\n")
                out.flush()
                print(arm, results[-1], flush=True)

    winner = select(results)
    setting = (winner["n"], winner["k"], winner["threshold"])
    again = score_setting(setting, arm, score)
    if again["fitness"] != winner["fitness"]:
        raise ValueError(f"{arm}: the winner {setting} scored {winner['fitness']}, then {again['fitness']}")
    if on_edge(winner):
        print(f"{arm}: the winner {setting} is on the grid's edge", flush=True)
    return {name: winner[name] for name in ("n", "k", "threshold", "fitness")}


def write_tuned(arm: str, winner: dict, path: Path = TUNED) -> None:
    tuned = json.loads(path.read_text()) if path.exists() else {}
    tuned[arm] = winner
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(tuned, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def score_with_t5(path: Path, arm: str) -> dict:
    from scoring.evaluator import score
    return score(path, arm, "train")


def main() -> None:
    for arm in sys.argv[1:] or TRAINING_PARTITIONS:
        write_tuned(arm, search_arm(arm, score_with_t5))


if __name__ == "__main__":
    main()
