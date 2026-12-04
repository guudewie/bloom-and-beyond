"""Load the final runs and baselines for the figures and tables.

Reads only files in the repo: `runs/final/` and `baselines/heldout/`. Totals are checked against
each run's manifest, and a mismatch raises rather than drawing a wrong figure.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from methods.claude_code.meter import calls as transcript_calls
from methods.cost import PRICES, call_cost

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "runs" / "final"
BASELINES = ROOT / "baselines" / "heldout"

# In reading order. `key` is the arm's part of a run name; `other` is the other arm of its dataset.
ARMS = {
    "military_history": {"key": "mh", "name": "Military history", "other": "wikipedia", "subset": True},
    "wikipedia": {"key": "wp", "name": "Wikipedia", "other": "military_history", "subset": False},
    "python": {"key": "py", "name": "Python", "other": "code", "subset": True},
    "code": {"key": "cd", "name": "Code", "other": "python", "subset": False},
}
METHODS = {"cc": "Claude Code", "sh": "ShinkaEvolve"}
LENGTHS = (6, 10, 16)
SELECTIVITIES = ("absent", "rare", "medium", "common")
# Query types ("cells"), e.g. "16/common", grouped by selectivity as Figure 5.3 shows them.
CELLS = [f"{n}/{s}" for s in SELECTIVITIES for n in LENGTHS]


@dataclass(frozen=True)
class Score:
    """One summary scored on the test partitions of one arm."""
    score: float
    pruning_ratio: float
    cells: dict[str, float]  # share of the pruning potential reached, per query type


@dataclass(frozen=True)
class Winner:
    run: str             # e.g. "cc-mh-03"
    method: str          # "cc" or "sh"
    arm: str             # the arm it searched on
    fitness: float       # training fitness
    own: Score           # test score on its own arm
    other: Score         # test score on the other arm, with its shared summary retrained there
    shared_kb: float


@dataclass(frozen=True)
class Spend:
    run: str
    method: str
    arm: str
    usd: dict[str, float]   # uncached input, cache writes, cache reads, output
    total: float            # the manifest's total, which the split must add up to
    tokens: dict[str, int]  # the same split, in tokens


def _score(path: Path) -> Score:
    d = json.loads(path.read_text())
    if not d["sound"]:
        raise ValueError(f"{path} is not sound")
    return Score(d["score"], d["pruning_ratio"], {c: v["potential_share"] for c, v in d["cells"].items()})


def runs() -> list[str]:
    return sorted(p.name for p in FINAL.iterdir() if p.is_dir() and p.name[:3] in ("cc-", "sh-"))


def _arm_of(run: str) -> str:
    key = run.split("-")[1]
    return next(a for a, v in ARMS.items() if v["key"] == key)


def winners() -> list[Winner]:
    out = []
    for run in runs():
        arm = _arm_of(run)
        own_path = FINAL / run / "heldout" / f"{arm}.json"
        d = json.loads(own_path.read_text())
        out.append(Winner(
            run=run, method=run[:2], arm=arm, fitness=d["training_fitness"],
            own=_score(own_path), other=_score(FINAL / run / "heldout" / f"{ARMS[arm]['other']}.json"),
            shared_kb=d["shared_summary_bytes"] / 1000,
        ))
    if len(out) != 24:
        raise ValueError(f"expected 24 final runs, found {len(out)}")
    return out


def baseline(arm: str, kind: str = "stoplist") -> Score:
    return _score(BASELINES / f"{arm}-{kind}.json")


def spend() -> list[Spend]:
    """Each run's cost per token type at list prices. Raises if the split misses the manifest's total,
    so a change in how manifests count tokens can't slip through."""
    out = []
    for run in runs():
        s = json.loads((FINAL / run / "manifest.json").read_text())["summary"]
        usd = {"input": 0.0, "write": 0.0, "read": 0.0, "output": 0.0}
        tok = {"input": 0, "write": 0, "read": 0, "output": 0}
        if run.startswith("cc-"):
            for model, m in s["models"].items():
                p, t = PRICES[model], m["tokens"]
                tok["input"] += t["input_tokens"]
                tok["write"] += t["cache_write_1h"] + t["cache_write_5m"]
                tok["read"] += t["cache_read_input_tokens"]
                tok["output"] += t["output_tokens"]
                usd["input"] += t["input_tokens"] * p["input"] / 1e6
                usd["write"] += (t["cache_write_1h"] * p["write_1h"] + t["cache_write_5m"] * p["write_5m"]) / 1e6
                usd["read"] += t["cache_read_input_tokens"] * p["read"] / 1e6
                usd["output"] += t["output_tokens"] * p["output"] / 1e6
        else:
            for model, t in s["tokens"].items():
                p = PRICES[model]
                tok["input"] += t["input_tokens"]
                tok["write"] += t["cache_creation_input_tokens"]
                tok["read"] += t["cache_read_input_tokens"]
                tok["output"] += t["output_tokens"]
                usd["input"] += t["input_tokens"] * p["input"] / 1e6
                usd["write"] += t["cache_creation_input_tokens"] * p["write_1h"] / 1e6
                usd["read"] += t["cache_read_input_tokens"] * p["read"] / 1e6
                usd["output"] += t["output_tokens"] * p["output"] / 1e6
            usd["input"] += s.get("embeddings_usd") or 0.0
        total = s["cost_usd"]
        if abs(sum(usd.values()) - total) > 0.005:
            raise ValueError(f"{run}: token split ${sum(usd.values()):.4f} != manifest ${total:.4f}")
        out.append(Spend(run, run[:2], _arm_of(run), usd, total, tok))
    return out


@dataclass(frozen=True)
class Candidate:
    usd: float              # what the run had spent when this was scored
    fitness: float | None   # training fitness; None if unsound or it crashed


@dataclass(frozen=True)
class Trace:
    """One run's search: the seed's fitness, then every candidate in scoring order."""
    run: str
    method: str
    arm: str
    seed: float
    candidates: list[Candidate]
    total: float            # what the run spent in all

    def best_so_far(self) -> list[tuple[float, float]]:
        """(cost, fitness) at the seed and at each new best."""
        steps = [(0.0, self.seed)]
        for c in self.candidates:
            if c.fitness is not None and c.fitness > steps[-1][1]:
                steps.append((c.usd, c.fitness))
        return steps


def _ts(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _shinka_trace(run: str, manifest: dict) -> tuple[float, list[Candidate], float]:
    """A program is charged every call started before it was stored, even calls still running then,
    since the run had already committed to them. Generation 0 is the seed."""
    d = FINAL / run
    calls = []
    for p in sorted((d / "llm_calls").glob("*.json")):
        c = json.loads(p.read_text())
        calls.append((_ts(c["timestamp"]), call_cost(c["model"], c.get("usage"))))
    con = sqlite3.connect(f"file:{d / 'shinka' / 'programs.sqlite'}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT generation, timestamp, combined_score, correct FROM programs "
                           "ORDER BY timestamp, generation").fetchall()
    finally:
        con.close()
    seeds = {score for gen, _, score, _ in rows if gen == 0}
    if len(seeds) != 1:
        raise ValueError(f"{run}: generation 0 has fitness {seeds}")
    cands = [Candidate(sum(usd for t, usd in calls if t <= ts), score if ok else None)
             for gen, ts, score, ok in rows if gen > 0]
    if len(cands) != manifest["summary"]["programs"] - 1:
        raise ValueError(f"{run}: {len(cands)} candidates, manifest has {manifest['summary']['programs']} programs")
    return seeds.pop(), cands, sum(usd for _, usd in calls)


def _claude_code_trace(run: str, manifest: dict) -> tuple[float, list[Candidate], float]:
    """A submission is charged every call made before the UTC time in its file name. The first
    submission is the seed, scored before the agent started."""
    d = FINAL / run
    calls = [(_ts(c["timestamp"]), call_cost(c["model"], c["usage"])) for c in transcript_calls(d / "claude").values()]
    subs = sorted((d / "work" / "submissions").glob("*.json"))
    seed = json.loads(subs[0].read_text())["fitness"]
    if abs(seed - manifest["summary"]["starting_fitness"]) > 1e-9:
        raise ValueError(f"{run}: first submission {seed} is not the seed {manifest['summary']['starting_fitness']}")
    cands = []
    for p in subs[1:]:
        s = json.loads(p.read_text())
        ts = datetime.strptime(p.name[:22], "%Y%m%d-%H%M%S-%f").replace(tzinfo=timezone.utc).timestamp()
        cands.append(Candidate(sum(usd for t, usd in calls if t <= ts), s["fitness"] if s["sound"] else None))
    if len(cands) != manifest["summary"]["submissions"]:
        raise ValueError(f"{run}: {len(cands)} submissions, manifest has {manifest['summary']['submissions']}")
    return seed, cands, sum(usd for _, usd in calls)


@dataclass(frozen=True)
class Program:
    """One program a search scored, the seed included."""
    run: str
    method: str
    arm: str
    order: int              # scoring order; 0 is the seed
    seed: bool
    sound: bool
    fitness: float          # training fitness; 0 if unsound or failed
    shared_kb: float | None
    build_ms: float | None  # build CPU per training partition
    check_us: float | None  # CPU to check one training partition against one query, in microseconds


def _program(run: str, order: int, seed: bool, sound: bool, fitness: float, m: dict) -> Program:
    cpu = m.get("cpu_seconds") or {}
    build = cpu.get("build")
    return Program(run, run[:2], _arm_of(run), order, seed, sound, fitness if sound else 0.0,
                   m["shared_summary_bytes"] / 1000 if m.get("shared_summary_bytes") is not None else None,
                   1000 * build / m["partitions"] if build is not None and m.get("partitions") else None,
                   1e6 * cpu["answer"] / m["checks"] if cpu.get("answer") and m.get("checks") else None)


def programs() -> list[Program]:
    """Every program each final run scored on the training partitions, in scoring order."""
    out = []
    for run in runs():
        d = FINAL / run
        if run.startswith("cc-"):
            for k, p in enumerate(sorted((d / "work" / "submissions").glob("*.json"))):
                m = json.loads(p.read_text())
                out.append(_program(run, k, k == 0, bool(m["sound"]), m["fitness"] or 0.0, m))
        else:
            con = sqlite3.connect(f"file:{d / 'shinka' / 'programs.sqlite'}?mode=ro", uri=True)
            try:
                rows = con.execute("SELECT generation, combined_score, correct, private_metrics FROM programs "
                                   "ORDER BY timestamp, generation").fetchall()
            finally:
                con.close()
            for k, (gen, score, ok, pm) in enumerate(rows):
                m = json.loads(pm) if pm else {}
                out.append(_program(run, k, gen == 0, bool(ok) and bool(m), score or 0.0, m))
    return out


@dataclass(frozen=True)
class Cpu:
    """CPU core-hours a run used outside its dollar budget."""
    run: str
    method: str
    arm: str
    scoring: float   # scoring every program, the seed included
    sandbox: float   # Claude Code's own scripts; 0 for ShinkaEvolve


def cpu() -> list[Cpu]:
    out = []
    for run in runs():
        d = FINAL / run
        if run.startswith("cc-"):
            metrics = [json.loads(p.read_text()) for p in sorted((d / "work" / "submissions").glob("*.json"))]
            sandbox = sum(json.loads(line).get("cpu_seconds") or 0.0
                          for line in (d / "log" / "cpu.jsonl").read_text().splitlines() if line.strip())
        else:
            con = sqlite3.connect(f"file:{d / 'shinka' / 'programs.sqlite'}?mode=ro", uri=True)
            try:
                metrics = [json.loads(pm) for (pm,) in con.execute("SELECT private_metrics FROM programs") if pm]
            finally:
                con.close()
            sandbox = 0.0
        scoring = sum(v for m in metrics for v in (m.get("cpu_seconds") or {}).values() if v)
        out.append(Cpu(run, run[:2], _arm_of(run), scoring / 3600, sandbox / 3600))
    return out


@dataclass(frozen=True)
class Production:
    """A summary's costs and pruning on its own arm's test partitions, for Section 6.3."""
    run: str                # a winner's run, or "baseline"
    arm: str
    skip: float             # pruning ratio
    build_ms: float         # build CPU per partition
    check_ms: float         # CPU to check one partition against one query


def _production(run: str, arm: str, path: Path) -> Production:
    d = json.loads(path.read_text())
    return Production(run, arm, d["pruning_ratio"], 1000 * d["cpu_seconds"]["build"] / d["partitions"],
                      1000 * d["answer_cpu_seconds"] / d["checks"])


def production() -> list[Production]:
    out = [_production("baseline", arm, BASELINES / f"{arm}-stoplist.json") for arm in ARMS]
    out += [_production(run, _arm_of(run), FINAL / run / "heldout" / f"{_arm_of(run)}.json") for run in runs()]
    return out


def traces() -> list[Trace]:
    """Each run's candidates with what it had spent by each. Raises unless the calls add up to the
    manifest's cost and the best candidate is the winner."""
    fitness = {w.run: w.fitness for w in winners()}
    out = []
    for run in runs():
        m = json.loads((FINAL / run / "manifest.json").read_text())
        seed, cands, calls_usd = (_claude_code_trace if run.startswith("cc-") else _shinka_trace)(run, m)
        total = m["summary"]["cost_usd"]
        if abs(calls_usd - total) > 0.005:
            raise ValueError(f"{run}: calls cost ${calls_usd:.4f}, manifest ${total:.4f}")
        best = max(c.fitness for c in cands if c.fitness is not None)
        for name, other in (("manifest", m["summary"]["best_fitness"]), ("winner", fitness[run])):
            if abs(best - other) > 1e-9:
                raise ValueError(f"{run}: best candidate {best} != {name} {other}")
        out.append(Trace(run, run[:2], _arm_of(run), seed, cands, total))
    return out
