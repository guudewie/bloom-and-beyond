"""ShinkaEvolve's evaluator: score one candidate and write what Shinka reads.

Shinka runs a copy of this file for every program, with `--program_path` and `--results_dir`, plus
`--arm`, `--split` and `--scorer` from job.extra_cmd_args in the run's shinka.yaml. It reads:

  correct.json  {"correct": bool, "error": str | null}. False for an invalid candidate (unsound,
                over budget, too slow, crashed), so Shinka doesn't treat it as a parent worth improving.
  metrics.json  combined_score is the fitness. public is shown to the model next to the score,
                text_feedback (methods/feedback.py) below it, and private holds the scorer's whole
                result, including the CPU and image of the scoring container.

The candidate never runs here: it runs in the scorer's child processes, on Modal by default. Shinka's
own run_shinka_eval isn't used, because it imports the candidate into the evaluating process.

score() returns a result for any program, however broken, so an exception means the scoring itself
failed, such as a lost connection. That must not count against the candidate, so the call is retried.
If it still fails, this exits without writing results. Shinka then records the candidate as invalid
with fitness 0, and methods/shinka/run.py counts it under scoring_failures in the manifest.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from methods.feedback import feedback_text

RETRY_WAITS_SECONDS = (15, 60, 300, 900)
PUBLIC_METRICS = {"pruning_ratio": "pruning_ratio", "shared_summary_bytes": "shared_summary_bytes",
                  "largest_summary_bytes": "largest_summary_bytes", "answer_core_seconds": "answer_cpu_seconds"}


def scorer(name: str):
    if name == "local":
        from scoring.evaluator import score
    else:
        from cloud.client import score
    return score


def score_with_retries(score, program: str, arm: str, split: str) -> dict:
    for wait in RETRY_WAITS_SECONDS:
        try:
            return score(program, arm, split)
        except Exception as exc:
            print(f"scoring failed, trying again in {wait} s: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(wait)
    return score(program, arm, split)


def is_valid(result: dict) -> bool:
    return bool(result["sound"]) and not result.get("over_answer_limit")


def metrics_of(result: dict) -> dict:
    public = {shown: float(result[name]) for shown, name in PUBLIC_METRICS.items() if result.get(name) is not None}
    return {"combined_score": result["fitness"], "public": public, "private": result,
            "text_feedback": feedback_text(result)}


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--split", default="train", choices=("train", "dev"))
    parser.add_argument("--scorer", default="modal", choices=("modal", "local"))
    args = parser.parse_args()

    result = score_with_retries(scorer(args.scorer), args.program_path, args.arm, args.split)
    metrics = metrics_of(result)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", metrics)
    write_json(out / "correct.json", {"correct": is_valid(result), "error": result.get("error")})
    print(metrics["text_feedback"])


if __name__ == "__main__":
    main()
