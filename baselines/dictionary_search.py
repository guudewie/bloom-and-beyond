"""Tune dictionary_filter.py on each arm's training partitions and queries, then score it held-out.

The grid, per arm:
- The stop-list threshold is the tuned seed's (baselines/tuned.json) and is not tuned again.
- DICT, the n-grams with an exact bit: 10,000, 20,000 and 30,000, with no long grams.
- Then, at the best DICT: long grams of 6 or 8 bytes, 5,000 or 10,000 of them.
- The Bloom filter's size is not tuned: it takes all the bytes the rest leaves free.

The winner is the sound setting with the highest fitness, the earlier one on a tie. Each setting's
score is appended to baselines/dictionary_scores/<arm>.jsonl as soon as it is known and a setting
already there is skipped. The winner goes to baselines/dictionary_tuned.json and is then scored on
the arm's held-out partitions and test queries, into baselines/heldout/<arm>-dictionary.json.

Scores come from scoring.evaluator on this machine, not from Modal. Pruning does not depend on the
machine; CPU times do, so they are not comparable with the Modal scores of the other programs.

Usage, from the repo root:
  uv run python -m baselines.dictionary_search [arm ...]
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from baselines.grid_search import TRAINING_PARTITIONS, TUNED

HERE = Path(__file__).parent
SCORES = HERE / "dictionary_scores"
WINNERS = HERE / "dictionary_tuned.json"
HELDOUT = HERE / "heldout"
DICTS = (10_000, 20_000, 30_000)
LONGS = ((6, 5_000), (8, 5_000), (6, 10_000), (8, 10_000))


def program_source(arm: str, dict_size: int, long_n: int, long_dict: int) -> str:
    """The source of the program for this setting, with its constants filled in."""
    threshold = json.loads(TUNED.read_text())[arm]["threshold"]
    constants = {"PARTITIONS": TRAINING_PARTITIONS[arm], "THRESHOLD": threshold, "DICT": dict_size,
                 "LONG_N": long_n, "LONG_DICT": long_dict}
    source = (HERE / "dictionary_filter.py").read_text()
    for name, value in constants.items():
        source, found = re.subn(rf"^{name} = .*$", f"{name} = {value!r}", source, flags=re.M)
        if found != 1:
            raise ValueError(f"dictionary_filter.py must define {name} exactly once")
    return source


def score_setting(setting: tuple, arm: str, split: str = "train") -> dict:
    from scoring.evaluator import score
    dict_size, long_n, long_dict = setting
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "program.py"
        path.write_text(program_source(arm, *setting))
        result = score(path, arm, split)
    return {"dict": dict_size, "long_n": long_n, "long_dict": long_dict, **result}


def best(results: list) -> dict:
    sound = [r for r in results if r["sound"]]
    if not sound:
        raise ValueError("no sound setting")
    return max(sound, key=lambda r: r["fitness"])


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def search_arm(arm: str) -> None:
    SCORES.mkdir(exist_ok=True)
    log = SCORES / f"{arm}.jsonl"
    results = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def run(settings: list) -> None:
        finished = {(r["dict"], r["long_n"], r["long_dict"]) for r in results}
        with log.open("a") as out:
            for setting in settings:
                if setting not in finished:
                    results.append(score_setting(setting, arm))
                    out.write(json.dumps(results[-1]) + "\n")
                    out.flush()
                    print(arm, setting, results[-1]["fitness"], results[-1]["sound"], flush=True)

    run([(d, 8, 0) for d in DICTS])
    dict_size = best([r for r in results if r["long_dict"] == 0])["dict"]
    run([(dict_size, n, size) for n, size in LONGS])

    winner = best(results)
    tuned = json.loads(WINNERS.read_text()) if WINNERS.exists() else {}
    tuned[arm] = {name: winner[name] for name in ("dict", "long_n", "long_dict", "fitness")}
    write_json(WINNERS, tuned)

    out = HELDOUT / f"{arm}-dictionary.json"
    if not out.exists():
        result = score_setting((winner["dict"], winner["long_n"], winner["long_dict"]), arm, "test")
        write_json(out, {"training_fitness": winner["fitness"], "scored_on_machine": "local", **result})
        print(arm, "held-out", result["fitness"], result["sound"], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or sorted(TRAINING_PARTITIONS):
        search_arm(name)
