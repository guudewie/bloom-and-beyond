"""Score final runs' winners and the baselines on held-out data, the reported results.

Rules:
- A run's winner is its program with the highest fitness, the earliest on a tie. It is chosen from
  training scores alone: a Claude Code run's work/submissions/*.json, a ShinkaEvolve run's
  shinka/gen_*/results/metrics.json.
- Each winner is scored on the held-out partitions and test queries of both arms of its dataset:
  its own arm (H1, H2) and the other one (H3). On the other arm the shared summary is learned again
  on that arm's training partitions, as scoring.evaluator does for every held-out score.
- Scores come from score_heldout on Modal (cloud.client.score with split "test") and nowhere else.
- The reported number is `score`: the share of the pruning potential reached, or 0 if the program
  pruned a partition that contains a query. The answer limit is a rule of the search, so going over
  it on held-out is recorded (`over_answer_limit`) but doesn't change the score.
- A winner's results are written to <run>/heldout/<arm>.json, the baselines' to
  baselines/heldout/<arm>-stoplist.json and <arm>-plain.json: the tuned Bloom filter with a
  stop-list (the seed) and the best sound one without, from baselines/grid_scores.
- Only runs under runs/final/ are scored. Finished outputs are skipped.

Usage, from the repo root:
  uv run python -m methods.heldout runs/final/cc-mh-01 [more runs]
  uv run python -m methods.heldout --all          every finished run under runs/final/
  uv run python -m methods.heldout --baselines
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from baselines.grid_search import SCORES, program_source, seed_source
from cloud.client import score as score_on_modal

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "runs" / "final"
OTHER_ARM = {"military_history": "wikipedia", "wikipedia": "military_history", "python": "code", "code": "python"}
HELDOUT_PARTITIONS = {"military_history": 1_720, "wikipedia": 26_468, "python": 2_145, "code": 18_207}
PARALLEL = 8  # scores running on Modal at a time


def winner(run: Path) -> tuple[Path, float]:
    """The run's program with the highest training fitness, and that fitness."""
    found = []
    for result in sorted(run.glob("work/submissions/*.json")):  # Claude Code, in time order
        found.append((json.loads(result.read_text())["fitness"], result.with_suffix(".py")))
    generations = sorted(run.glob("shinka/gen_*"), key=lambda folder: int(folder.name.split("_")[1]))
    for generation in generations:  # ShinkaEvolve
        metrics = generation / "results" / "metrics.json"
        if metrics.exists():
            found.append((json.loads(metrics.read_text()).get("combined_score") or 0.0, generation / "main.py"))
    if not found:
        raise ValueError(f"{run} has no scored program")
    fitness, program = max(found, key=lambda pair: pair[0])  # max keeps the first of equals
    return program, fitness


def plain_source(arm: str) -> str:
    rows = [json.loads(line) for line in (SCORES / f"{arm}.jsonl").read_text().splitlines()]
    best = max((row for row in rows if row["threshold"] is None and row["sound"]), key=lambda row: row["fitness"])
    return program_source(arm, best["n"], best["k"], None)


def score_to(out: Path, source: bytes, arm: str, about: dict) -> str:
    """Score one program on one arm's held-out data and save the result; skip if it is there."""
    if out.exists():
        return f"skipped   {out.relative_to(ROOT)}"
    with tempfile.NamedTemporaryFile(suffix=".py") as program:
        program.write(source)
        program.flush()
        result = score_on_modal(program.name, arm, "test")
    if result.get("container_died"):
        return f"FAILED    {out.relative_to(ROOT)}: {result['error']}"
    if result["partitions"] != HELDOUT_PARTITIONS[arm] or not result["partition_set"].endswith("_heldout"):
        raise RuntimeError(f"{out}: scored {result['partitions']} partitions of {result['partition_set']}")
    sound = result["error"] is None and result["violations"] == 0
    result.pop("config", None)
    record = {**about, "scored_on": arm, "score": result["potential_share"] if sound else 0.0,
              "program_sha256": hashlib.sha256(source).hexdigest(),
              "scored": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result}
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=1))
    temporary.rename(out)
    return f"{record['score']:.4f}    {out.relative_to(ROOT)}"


def jobs_for_run(run: Path) -> list[tuple]:
    run = run.resolve()
    if run.parent != FINAL:
        raise ValueError(f"{run} is not a run under runs/final/")
    manifest = json.loads((run / "manifest.json").read_text())
    if "ended" not in manifest:
        raise ValueError(f"{run.name} has not ended")
    program, fitness = winner(run)
    about = {"run": f"final/{run.name}", "searched_on": manifest["arm"],
             "program": str(program.relative_to(ROOT)), "training_fitness": fitness}
    return [(run / "heldout" / f"{arm}.json", program.read_bytes(), arm, about)
            for arm in (manifest["arm"], OTHER_ARM[manifest["arm"]])]


def jobs_for_baselines() -> list[tuple]:
    jobs = []
    for arm in OTHER_ARM:
        for name, source in (("stoplist", seed_source(arm)), ("plain", plain_source(arm))):
            about = {"baseline": name, "searched_on": None, "program": f"baselines, tuned for {arm}"}
            jobs.append((ROOT / "baselines" / "heldout" / f"{arm}-{name}.json", source.encode(), arm, about))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true", help="every finished run under runs/final/")
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    runs = list(args.runs)
    if args.all:
        runs += [folder for folder in sorted(FINAL.iterdir())
                 if (folder / "manifest.json").exists() and "ended" in json.loads((folder / "manifest.json").read_text())]
    jobs = [job for run in runs for job in jobs_for_run(run)] + (jobs_for_baselines() if args.baselines else [])
    if not jobs:
        parser.error("nothing to score: name runs, or pass --all or --baselines")
    with ThreadPoolExecutor(PARALLEL) as pool:
        for line in pool.map(lambda job: score_to(*job), jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
