"""Run ShinkaEvolve on one arm: set up the run dir, start the proxy, run Shinka, record the result.

Rules:
- The run dir's name says the arm and the seed: runs/<smoke|final>/sh-<mh|wp|py|cd>-<nn>, with seed nn,
  so runs on an arm differ in their seed. Numbers are never reused, and a dir that exists is refused.
- The search starts from the arm's tuned seed (baselines/grid_search.py), without its docstring, all
  between Shinka's EVOLVE-BLOCK markers. The docstring describes the seed, and outside the markers
  it would stay on every program, whatever its code became. The system message has the rules.
- Scores come from Modal (cloud/client.py). --split dev scores on the dev sample, and --scorer local
  on this machine; both are for checking the wiring only.
- Concurrency comes from `runner:` in the config: by default one evaluation at a time and up to two
  model calls in flight, as in the pilot, since concurrency decides how much of the population a
  proposal sees. Shinka's own defaults are 4 evaluations, 6 proposals and 2 database workers.
- Shinka has no seed of its own. This seeds Python's and NumPy's generators, but calls run
  concurrently, so a run isn't reproducible call for call.
- A run ends at its budget (`budget_usd`, or --budget): once it has spent that much, at T10's prices
  (methods/cost.py), no new proposal starts. Proposals already running finish, judge calls included,
  so a run goes a little over; the manifest records by how much. Spent means every model call, failed
  ones too, and every embedding (proxy.Meter). `generations` is only a cap. Shinka's own budget check
  is kept but reads the meter: its own total prices all input alike and adds a guess for proposals in
  flight.
- --resume continues a stopped run up to --generations in total and its budget, or --budget: Shinka
  resumes by itself from its database, and the meter from the run's files. The proxy takes its first
  port, since Shinka keeps the model names it saw. A gen_<n>/ without a program is removed first, so
  Shinka can write it again.

Writes to the run dir:
  manifest.json  commit, uncommitted changes, config, seed, models, versions, budget; after the run
                 also the CPUs and images that scored it, scoring failures, token types and cost (T13)
  shinka.yaml    the config exactly as Shinka reads it
  task/          initial.py and evaluate.py, the task dir Shinka evolves
  shinka/        Shinka's own output: its database, one gen_<n>/ per program, its logs
  llm_calls/     every model call, with its cost (methods/shinka/proxy.py)
  embeddings.jsonl  the cost of every embedding, which doesn't go through the proxy
and a row in runs/README.md when the run ends. Stop a run with SIGTERM or Ctrl-C: that records it and
ends its model calls. After `kill -9` or a crash, check for a `claude -p` left running.

Needs: for models with `route: api` ANTHROPIC_API_KEY, for models with `route: cli` the Claude login
(`claude auth status`); GEMINI_API_KEY for Shinka's novelty filter; and for Modal the deployed scorer.
Keys come from the environment, else .env, else, in a worktree, the main checkout's .env. In a
worktree, set BLOOM_DATA.

Usage, from the repo root, in the background with a log:
  uv run python -m methods.shinka.run runs/final/sh-mh-01
  uv run python -m methods.shinka.run runs/final/sh-mh-01 --resume
  uv run python -m methods.shinka.run runs/smoke/sh-mh-05 --budget 0.50 --split dev
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

# Before NumPy or scikit-learn load. See patch_shinka().
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import yaml
from dotenv import dotenv_values

from methods.cost import EMBEDDING_PRICE
from methods.shinka import proxy
from methods.task import starting_program, task_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = {"mh": "military_history", "wp": "wikipedia", "py": "python", "cd": "code"}
RUN_NAME = re.compile(rf"sh-({'|'.join(ARMS)})-(\d+)")
INDEX_HEADER =("# Runs\n\nOne row per run. Each run's manifest.json has the rest.\n\n"
                "| Run | Method | Arm | Split | Programs | Best fitness | Cost (USD) | Commit | Ended |\n"
                "|---|---|---|---|---:|---:|---:|---|---|\n")


# --- the task ---------------------------------------------------------------------

def initial_program(seed: str) -> str:
    """The seed without its docstring, all of it between the markers."""
    docstring_end = ast.parse(seed).body[0].end_lineno
    body = "\n".join(seed.splitlines()[docstring_end:]).strip("\n")
    return f"# EVOLVE-BLOCK-START\n{body}\n# EVOLVE-BLOCK-END\n"


def system_message(arm: str) -> str:
    message = (HERE / "system_message.txt").read_text(encoding="utf-8").strip("\n")
    return message.replace("{task}", task_text(arm, starting_program(arm)).strip("\n"))


def shinka_config(config: dict, port: int, arm: str, split: str, scorer: str, budget: float) -> dict:
    """The config as Shinka gets it: model names pointing at the proxy, the prompt, the evaluator's
    arguments, the budget."""
    evo = dict(config["evo"])
    for key in ("llm_models", "novelty_llm_models"):
        if evo.get(key):
            evo[key] = [f"local/{model}@http://127.0.0.1:{port}/v1" for model in evo[key]]
    evo["task_sys_msg"] = system_message(arm)
    evo["max_api_costs"] = budget
    return {"evo": evo, "db": config["db"], "job": {"extra_cmd_args": {"arm": arm, "split": split, "scorer": scorer}}}


def write_task(run: Path, arm: str) -> None:
    from baselines.grid_search import seed_source

    task = run / "task"
    task.mkdir()
    (task / "initial.py").write_text(initial_program(seed_source(arm)), encoding="utf-8")
    shutil.copy(HERE / "evaluate.py", task / "evaluate.py")


# --- the record -------------------------------------------------------------------

def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def repo_state() -> dict:
    return {"commit": git("rev-parse", "HEAD"), "uncommitted": git("status", "--short").splitlines()}


def read_manifest(run: Path) -> dict:
    return json.loads((run / "manifest.json").read_text())


def write_manifest(run: Path, manifest: dict) -> None:
    path = run / "manifest.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.rename(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def summarize(run: Path) -> dict:
    """What the run's files say after it ended. Independent of Shinka's database."""
    # A folder without main.py is a proposal that failed before it was scored. So is one with Shinka's
    # failure.json, even with a main.py: a proposal it gave up on before evaluating, by the stage that
    # failed (novelty: the judge rejected every attempt).
    folders = list((run / "shinka").glob("gen_*"))
    failed_proposals = Counter(json.loads((folder / "failure.json").read_text()).get("failure_stage", "unknown")
                               for folder in folders if (folder / "failure.json").exists())
    programs = [folder for folder in folders if (folder / "main.py").exists() and not (folder / "failure.json").exists()]
    results = []
    failures = 0
    for folder in programs:
        path = folder / "results" / "metrics.json"
        if not path.exists():
            failures += 1
            continue
        results.append(json.loads(path.read_text())["private"])
        failures += bool(results[-1].get("container_died"))
    cpus = Counter("{vendor} {family}/{model}".format(**r["cpu"]) for r in results if r.get("cpu"))
    tokens: dict[str, Counter] = {}
    cost_by_model: Counter = Counter()
    cli_cost = 0.0
    calls = failed_calls = 0
    for path in (run / "llm_calls").glob("*.json"):
        call = json.loads(path.read_text())
        calls += 1
        failed_calls += not call["response"].strip()
        cli_cost += call["extra"].get("total_cost_usd") or 0.0
        usage = call["usage"] or {}
        cost_by_model[call["model"]] += call["cost_usd"]
        tokens.setdefault(call["model"], Counter()).update(
            {name: usage.get(name) or 0 for name in ("input_tokens", "cache_creation_input_tokens",
                                                     "cache_read_input_tokens", "output_tokens")}
            # the thinking part of output_tokens, which only the API reports
            | {"thinking_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens", 0)})
    cost = proxy.spent(run)
    return {"programs": len(programs), "best_fitness": max((r["fitness"] for r in results), default=None),
            "scoring_failures": failures, "failed_proposals": dict(failed_proposals), "cpus": dict(cpus),
            "images": sorted({r["image_id"] for r in results if r.get("image_id")}),
            "model_calls": calls, "failed_model_calls": failed_calls, "tokens": tokens,
            "cost_by_model_usd": {model: round(usd, 4) for model, usd in cost_by_model.items()},
            "cost_usd": round(cost["total_usd"], 4), "embeddings_usd": round(cost["embeddings_usd"], 4),
            # the CLI's own figure, a check on cost_usd's model calls; runs through the API have none
            "cli_cost_usd": round(cli_cost, 4) if cli_cost else None}


def index_row(run: Path, manifest: dict, summary: dict) -> str:
    best = summary["best_fitness"]
    return (f"| {run.parent.name}/{run.name} | ShinkaEvolve | {manifest['arm']} | {manifest['split']} "
            f"| {summary['programs']} | {'' if best is None else f'{best:.4f}'} | {summary['cost_usd']:.2f} "
            f"| {manifest['commit'][:7]} | {manifest['ended'][:10]} |\n")


def update_index(run: Path, row: str) -> None:
    """Add the run's row to runs/README.md, or replace it after a resume."""
    index = run.parent.parent / "README.md"
    lines = index.read_text().splitlines(keepends=True) if index.exists() else [INDEX_HEADER]
    start = f"| {run.parent.name}/{run.name} |"
    lines = [line for line in lines if not line.startswith(start)] + [row]
    index.write_text("".join(lines))


def finish(run: Path) -> None:
    manifest = read_manifest(run)
    summary = summarize(run)
    if manifest.get("budget_usd") is not None:
        summary["over_budget_usd"] = round(max(0.0, summary["cost_usd"] - manifest["budget_usd"]), 4)
    manifest.update(ended=now(), summary=summary)
    write_manifest(run, manifest)
    update_index(run, index_row(run, manifest, summary))
    print(json.dumps(summary, indent=1))


# --- running ----------------------------------------------------------------------

def env_files() -> list[Path]:
    """Where keys are looked up after the environment: this checkout's .env, then the main checkout's."""
    main = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
    return list(dict.fromkeys([ROOT / ".env", main / ".env"]))


def require_key(name: str, needed_by: str) -> None:
    """Put the key into the environment, where the proxy's client and Shinka read it, or stop."""
    for path in env_files():
        value = os.environ.get(name) or (dotenv_values(path).get(name) if path.exists() else None)
        if value:
            os.environ[name] = value
            return
    sys.exit(f"{needed_by} needs {name}, which is neither set nor in {' or '.join(map(str, env_files()))}")


def routes(config: dict) -> set[str]:
    """The routes of the models the run uses."""
    used = [model for key in ("llm_models", "novelty_llm_models") for model in config["evo"].get(key) or []]
    return {proxy.route(config["models"][model]) for model in used}


def cli_version() -> str:
    return subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()


def check_setup(config: dict, scorer: str) -> None:
    """Stop here instead of in Shinka's retries."""
    if "api" in routes(config):
        require_key("ANTHROPIC_API_KEY", "the models with route api")
    if "cli" in routes(config):
        if not shutil.which("claude"):
            sys.exit("the models with route cli need the claude CLI, which isn't on the PATH")
        status = subprocess.run(["claude", "auth", "status"], capture_output=True, text=True,
                                env=proxy.cli_environment("none"))
        if status.returncode:
            sys.exit("claude isn't logged in: run claude auth login")
    embedding = config["evo"].get("embedding_model") or ""
    if embedding.startswith("gemini"):
        require_key("GEMINI_API_KEY", embedding)
    if scorer == "modal":
        import modal

        from cloud.client import APP
        modal.Function.from_name(APP, "score").hydrate()


def patch_shinka(meter: proxy.Meter) -> None:
    """What Shinka 0.0.7 needs changed to run these settings. None of it touches the search."""
    from shinka.core.async_runner import ShinkaEvolveRunner
    from shinka.embed import embedding
    from shinka.embed.embedding import EmbeddingClient
    from shinka.embed.providers import pricing
    from shinka.llm.providers import local_openai

    # Shinka fits a Gaussian mixture on the raw embeddings, on a database thread, and that crashes the
    # process (SIGSEGV, SIGBUS; sh-mh-03 to 11). The cluster ids only colour its WebUI: parent selection,
    # islands and the novelty filter never read them. So every program gets cluster 0.
    EmbeddingClient.get_embedding_clusters = lambda self, embeddings, num_clusters=4, verbose=False: \
        np.zeros(len(embeddings), dtype=int)
    # Shinka lists only gemini-embedding-2-preview and refuses a name it doesn't list.
    pricing._PRICING_DF.loc["gemini-embedding-2"] = ["google", EMBEDDING_PRICE / 1e6]

    # Every embedding's cost goes to the meter. Both of Shinka's embedding paths call this function.
    embed = embedding._get_google_embeddings_and_cost

    def counted_embed(*args, **kwargs):
        vectors, cost = embed(*args, **kwargs)
        meter.add_embedding(cost)
        return vectors, cost

    embedding._get_google_embeddings_and_cost = counted_embed

    # The budget: Shinka starts no new proposal once this reaches max_api_costs. Its own figure would
    # price cached input like uncached, miss failed calls and add a guess for proposals in flight.
    ShinkaEvolveRunner._get_committed_cost = lambda self: meter.total

    # Shinka sees only token totals, and would count $0 for a model behind the proxy. The proxy sends
    # each call's exact cost along (usage.cost_usd), so Shinka's WebUI shows the meter's figures. Shinka
    # reads a call's usage and prices it in the same step, with no await between.
    read_usage = local_openai._extract_usage
    last_cost = threading.local()

    def extract_usage(response):
        usage = getattr(response, "usage", None)
        last_cost.usd = float(getattr(usage, "cost_usd", 0.0) or (getattr(usage, "model_extra", None) or {}).get("cost_usd", 0.0))
        return read_usage(response)

    local_openai._extract_usage = extract_usage
    local_openai._extract_costs = lambda model, in_tokens, out_tokens: (getattr(last_cost, "usd", 0.0), 0.0)


RUNNER = {"max_evaluation_jobs": 1, "max_proposal_jobs": 2, "max_db_workers": 1}


def run_shinka(run: Path, seed: int, generations: int, runner: dict) -> None:
    from shinka.cli.run import main as shinka_main

    random.seed(seed)
    np.random.seed(seed)
    # Shinka copies this environment to evaluate.py, which runs from Shinka's results dir.
    os.environ["PYTHONPATH"] = str(ROOT)
    if shutil.which("caffeinate"):  # keeps the Mac from idle-sleeping; closing the lid still stops the run
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    code = shinka_main(["--task-dir", str(run / "task"), "--results_dir", str(run / "shinka"),
                        "--num_generations", str(generations), "--config-fname", str(run / "shinka.yaml"),
                        *[arg for name, value in {**RUNNER, **runner}.items()
                          for arg in (f"--{name.replace('_', '-')}", str(value))]])
    if code:
        raise SystemExit(code)


def write_shinka_config(run: Path, config: dict, port: int, manifest: dict) -> None:
    config = shinka_config(config, port, manifest["arm"], manifest["split"], manifest["scorer"], manifest["budget_usd"])
    (run / "shinka.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=100))


def start(run: Path, config: dict, arm: str, seed: int, split: str, scorer: str, budget: float) -> proxy.Meter:
    run.mkdir(parents=True)
    meter = proxy.Meter(run)
    port = proxy.serve(config["models"], run / "llm_calls", meter=meter)
    write_task(run, arm)
    manifest = {
        "run": run.name, "method": "shinka", "arm": arm, "seed": seed, "split": split, "scorer": scorer,
        "budget_usd": budget, "models": config["models"], "config": config, "port": port, "started": now(),
        **repo_state(),
        "routes": sorted(routes(config)),
        "versions": {"shinka": version("shinka-evolve"), "anthropic": version("anthropic"),
                     **({"claude": cli_version()} if "cli" in routes(config) else {})},
    }
    write_shinka_config(run, config, port, manifest)
    write_manifest(run, manifest)
    return meter


def resume(run: Path, budget: float | None) -> tuple[dict, proxy.Meter]:
    manifest = read_manifest(run)
    meter = proxy.Meter(run)
    proxy.serve(manifest["models"], run / "llm_calls", manifest["port"], meter=meter)
    removed = []
    for folder in (run / "shinka").glob("gen_*"):
        if not (folder / "main.py").exists():
            shutil.rmtree(folder)
            removed.append(folder.name)
    if budget is not None:
        manifest["budget_usd"] = budget
    manifest.setdefault("budget_usd", None)  # runs from before the budget ran on generations only
    write_shinka_config(run, manifest["config"], manifest["port"], manifest)
    manifest.setdefault("resumes", []).append({"at": now(), "removed": removed, "spent_usd": round(meter.total, 4),
                                               "budget_usd": manifest["budget_usd"], **repo_state()})
    write_manifest(run, manifest)
    return manifest, meter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the run dir, runs/<smoke|final>/sh-<mh|wp|py|cd>-<nn>")
    parser.add_argument("--generations", type=int, help="default: the config's; with --resume, the total")
    parser.add_argument("--budget", type=float, help="USD; default: the config's; with --resume, the total")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--split", default="train", choices=("train", "dev"))
    parser.add_argument("--scorer", default="modal", choices=("modal", "local"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    run = args.run.resolve()
    name = RUN_NAME.fullmatch(run.name)
    if not name:
        sys.exit(f"{run.name} isn't a run name: sh-<{'|'.join(ARMS)}>-<nn>")
    arm, seed = ARMS[name[1]], int(name[2])
    os.chdir(ROOT)  # Shinka loads .env from where it starts

    # Kept from the pilot, whose runs completed with it and with OMP_NUM_THREADS above: macOS gives
    # threads 512 KB of stack, and Shinka runs scikit-learn's PCA on a database thread.
    threading.stack_size(64 * 1024 * 1024)
    if args.resume:
        if not (run / "manifest.json").exists():
            sys.exit(f"{run} has no manifest.json: nothing to resume")
        config = read_manifest(run)["config"]
        check_setup(config, read_manifest(run)["scorer"])
        manifest, meter = resume(run, args.budget)
    else:
        if run.exists():
            sys.exit(f"{run} already exists: take a new number, or --resume to continue it")
        config = yaml.safe_load(args.config.read_text())
        check_setup(config, args.scorer)
        meter = start(run, config, arm, seed, args.split, args.scorer,
                      config["budget_usd"] if args.budget is None else args.budget)

    def stop(signum: int, frame: object) -> None:
        """Record the run and end its model calls: exiting closes the API's connections, and the CLI's
        processes would otherwise outlive it and keep spending."""
        proxy.stop_calls()
        finish(run)
        os._exit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    patch_shinka(meter)
    try:
        run_shinka(run, seed, args.generations or config["generations"], config.get("runner") or {})
    finally:
        finish(run)


if __name__ == "__main__":
    main()
