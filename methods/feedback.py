"""What the model is told about one scored program, in the words both methods share.

feedback_text(result) takes what scoring.evaluator.score or cloud.client.score returns: why a program
is invalid, the budget accounting, the time limits and what was used of them, and the twelve cells
the score averages.
"""
from __future__ import annotations


def verdict(result: dict) -> str:
    if result.get("error"):
        return f"INVALID, scores 0: {result['error']}"
    violations = (result.get("violations") or 0) + (result.get("probe_violations") or 0)
    if violations:
        return (f"UNSOUND, scores 0: {violations:,} partition/query pairs were skipped although the "
                f"partition contains the query")
    if result.get("over_answer_limit"):
        return (f"TOO SLOW, scores 0: answering took {result['answer_cpu_seconds']} core-seconds, "
                f"over the {result['config']['answer_limit_core_seconds']}-second limit")
    return f"valid: score {result['fitness']:.4f}, pruning {result['pruning_ratio']:.1%} of partitions"


def budget(result: dict) -> str:
    if result.get("summary_budget_bytes") is None:
        return "budget: not reached (the program failed before its summaries were built)"
    line = (f"budget: shared summary {result['shared_summary_bytes']:,} bytes, charging "
            f"{result['shared_charge_bytes']:,} bytes per partition, so each summary may be "
            f"{result['summary_budget_bytes']:,} bytes")
    if result.get("largest_summary_bytes") is not None:
        line += f"; largest summary {result['largest_summary_bytes']:,} bytes"
    return line


def limits(result: dict) -> str:
    if result.get("answer_cpu_seconds") is None:
        return ""
    config = result["config"]
    return (f"time: answering {result['answer_cpu_seconds']} of {config['answer_limit_core_seconds']} core-seconds; "
            f"training {result['train_seconds']} of {config['train_timeout_seconds']} seconds")


def cells(result: dict) -> str:
    if not result.get("cells"):
        return ""
    rows = [f"{'length/group':14} {'score':>6} {'pruned%':>8} {'potential%':>11}"]
    for name, cell in result["cells"].items():
        rows.append(f"{name:14} {cell['potential_share']:>6.3f} {cell['pruning_ratio'] * 100:>8.1f} "
                    f"{cell['pruning_potential'] * 100:>11.1f}")
    return "score per query length (bytes) and selectivity group:\n" + "\n".join(rows)


def feedback_text(result: dict) -> str:
    return "\n".join(part for part in (verdict(result), budget(result), limits(result), cells(result)) if part)
