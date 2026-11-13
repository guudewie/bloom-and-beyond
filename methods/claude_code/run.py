"""Run one Claude Code agent on an arm in a Modal Sandbox, and record what it did.

The agent gets the brief as CLAUDE.md, the training partitions and the submit command, and no
prescribed workflow. The run ends once it has spent its budget, or after the agent ends IDLE_STOP
turns in a row without calling a tool. hooks.py enforces both, and the brief mentions neither.

A run dir is named runs/<smoke|final>/cc-<mh|wp|py|cd>-<nn>, and a number is never reused:
  work/          the agent's working dir and git repository: summary.py (the arm's tuned seed),
                 CLAUDE.md, scratch/, and submissions/, which starts with the seed's score
  claude/        the CLI's config dir, with the transcripts the cost is computed from
  log/           the CLI's output, CPU per tool call, budget.json or idle.json when a rule ended the run,
                 and on Modal earlyoom.txt, the memory watchdog's report
  manifest.json  the settings at start; finish adds the cost, the submissions and the best score

On Modal the run dir lives on a volume of its own, mounted at /runs, and the training partitions on
bloom-agent, read-only at /data. finish copies the run dir back without scratch/'s data files (only
scripts and notes), keeps the agent's repository as work/work.bundle, and adds a row to runs/README.md.

Needs: the deployed scorer (cloud/app.py), the bloom-agent volume (cloud/upload.py), the Modal
secret claude-oauth holding CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`), and, in a git
worktree, BLOOM_DATA set to the data dir.

Usage, from the repo root:
  uv run python -m methods.claude_code.run start runs/smoke/cc-mh-01 --budget 5     # Opus unless --model
  uv run python -m methods.claude_code.run status runs/smoke/cc-mh-01   # running or ended, spend, submissions
  uv run python -m methods.claude_code.run watch runs/smoke/cc-mh-01    # follow the agent live; Ctrl-C leaves it running
  uv run python -m methods.claude_code.run finish runs/smoke/cc-mh-01   # once it has ended: copy back and record
  uv run python -m methods.claude_code.run stop runs/smoke/cc-mh-01     # end it now, then finish
  uv run python -m methods.claude_code.run resume runs/smoke/cc-mh-01   # continue an interrupted run; --budget raises it
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from methods.claude_code import meter
from methods.task import starting_program, task_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = {"mh": "military_history", "wp": "wikipedia", "py": "python", "cd": "code"}
RUN_NAME = re.compile(rf"cc-({'|'.join(ARMS)})-(\d+)")
MODELS = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5", "claude-fable-5-2")  # Haiku: wiring checks only
EFFORT = "medium"
CLI_VERSION = "2.1.316"  # pinned, with the autoupdater off
# No internet, as in CORAL's reported runs. Every other tool of the CLI is on, subagents included.
# SendToProject(Context), switched on server-side after final/cc-mh-03 despite the pinned CLI, send to the
# account's claude.ai projects: off, so every run has the tools cc-mh-01 and 03 had.
DISALLOWED_TOOLS = ["WebFetch", "WebSearch", "SendToProject", "SendToProjectContext"]
START_PROMPT = "Find the highest-scoring summary you can. CLAUDE.md has the task."
# Idle rounds in a row (turns ended without a tool call) that end the run; see hooks.py.
IDLE_STOP = 10
RESUME_PROMPT = "The run was interrupted. Continue with the task in CLAUDE.md."

APP = "bloom-claude-code"
RUNS_VOLUME = "bloom-runs"  # shared by the runs up to smoke/ar-mh-04; later runs get their own
AGENT_VOLUME = "bloom-agent"
SANDBOX_HOURS = 24  # Modal's maximum
# Billed at max(request, use): a small request while the agent waits on the model, bursting when it studies data.
SANDBOX_CPU = (1.0, 8.0)
# 32 GiB limit: an n-gram count over all of an arm's partitions takes about 14 GB of hashes before
# sorting, and scripts may run in parallel (subagents, background tasks). Going over kills the whole
# sandbox, CLI included (final/cc-mh-02), so on Modal a watchdog kills the largest process instead once
# less than 10% is free, never the CLI: the agent sees its script killed and the run goes on.
SANDBOX_MEMORY = (4096, 32768)
WATCHDOG = "earlyoom -m 10 -r 60 --avoid '^(claude|node)$'"
INDEX_HEADER = ("# Runs\n\nOne row per run. Each run's manifest.json has the rest.\n\n"
                "| Run | Method | Arm | Split | Programs | Best fitness | Cost (USD) | Commit | Ended |\n"
                "|---|---|---|---|---:|---:|---:|---|---|\n")


# --- the run dir ------------------------------------------------------------------

def initial_program(seed: str) -> str:
    """The seed without its docstring: the same starting code ShinkaEvolve gets."""
    docstring_end = ast.parse(seed).body[0].end_lineno
    return "\n".join(seed.splitlines()[docstring_end:]).strip("\n") + "\n"


def data_folder(arm: str, split: str) -> str:
    """The partitions the agent studies, relative to the data dir: the ones it is scored on."""
    dataset = json.loads((ROOT / "scoring" / "config.json").read_text())["arms"][arm]["dataset"]
    folder = "queries_dev" if split == "dev" else "queries_250kb"
    data = Path(os.environ.get("BLOOM_DATA", ROOT / "data"))
    partition_set = json.loads((data / dataset / folder / "manifest.json").read_text())["partition_sets"][f"{arm}_train"]
    return f"{dataset}/partitions_250kb/{partition_set}"


def brief_text(arm: str, data_dir: str) -> str:
    """The agent's CLAUDE.md: brief.md filled in with the arm's facts and the task text ShinkaEvolve
    also gets. It is brief.md in the repo, since a CLAUDE.md here would instruct any Claude Code
    session working on this repo."""
    config = json.loads((ROOT / "scoring" / "config.json").read_text())
    unit = "article" if config["arms"][arm]["dataset"] == "wikipedia" else "source file"
    template = (HERE / "brief.md").read_text()
    filled = template.format(task="{task}", data_dir=data_dir, unit=unit,
                             partitions=config["arms"][arm]["training_partitions"])
    return filled.replace("{task}", task_text(arm, starting_program(arm)).strip("\n"))


def git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, check=True).stdout.strip()


def write_run_dir(run: Path, arm: str, data_dir: str) -> None:
    from baselines.grid_search import seed_source

    work = run / "work"
    work.mkdir(parents=True)
    (run / "claude").mkdir()
    (run / "log").mkdir()
    (work / "summary.py").write_text(initial_program(seed_source(arm)))
    (work / "CLAUDE.md").write_text(brief_text(arm, data_dir))
    (work / ".gitignore").write_text("scratch/\n__pycache__/\n")
    (work / "scratch").mkdir()
    git(work, "init", "-q", "-b", "main")
    git(work, "-c", "user.name=claude-code", "-c", "user.email=claude-code@localhost", "add", "-A")
    git(work, "-c", "user.name=claude-code", "-c", "user.email=claude-code@localhost",
        "commit", "-q", "-m", "start from the tuned seed")


def score_starting_program(work: Path, arm: str, split: str) -> float:
    """Score summary.py as the run's first submission, before the agent starts; its fitness."""
    from methods.claude_code import submit
    result = submit.score(work / "summary.py", arm, split)
    if not result.get("fitness"):
        sys.exit(f"the starting program scored {result.get('fitness')}: {result.get('error')}")
    submit.save(result, Path("summary.py"), "starting program", work, starting=True)
    git(work, "-c", "user.name=claude-code", "-c", "user.email=claude-code@localhost", "add", "-A")
    git(work, "-c", "user.name=claude-code", "-c", "user.email=claude-code@localhost",
        "commit", "-q", "-m", "score the starting program")
    return result["fitness"]


def settings(python: str) -> dict:
    """The CLI's settings: the hooks of hooks.py."""
    def hook(event: str) -> list:
        return [{"matcher": "*", "hooks": [{"type": "command", "command": f"{python} -m methods.claude_code.hooks {event}"}]}]
    return {"hooks": {"PreToolUse": hook("pre"), "PostToolUse": hook("post"), "PostToolUseFailure": hook("post"),
                      "Stop": [{"hooks": hook("stop")[0]["hooks"]}]}}


def agent_command(run: str, repo: str, python: str, model: str, resume: bool) -> str:
    """The shell command that runs the agent from the run dir, the same here and in the sandbox."""
    cli = ["claude", "-p", RESUME_PROMPT if resume else START_PROMPT, *(["--continue"] if resume else []),
           "--model", model, "--effort", EFFORT, "--permission-mode", "bypassPermissions",
           "--disallowed-tools", ",".join(DISALLOWED_TOOLS), "--strict-mcp-config",
           "--settings", f"{run}/log/settings.json",
           "--output-format", "stream-json", "--verbose"]
    # No --max-budget-usd: the CLI would show the agent its budget and spend (smoke/ar-mh-03).
    # mkdir: the volume upload drops empty folders, so scratch/ is made where the agent runs.
    return (f"cd {shlex.quote(run)}/work || {{ echo 'no run dir at {run}' >&2; exit 2; }}; mkdir -p scratch; {shlex.join(cli)} < /dev/null >> ../log/stream.jsonl 2>> ../log/stderr.txt; "
            f"echo $? >> ../log/exit_codes.txt")


def agent_environment(run: str, repo: str, arm: str, split: str, budget_usd: float) -> dict:
    return {"CLAUDE_CONFIG_DIR": f"{run}/claude", "CC_LOG": f"{run}/log", "CC_BUDGET_USD": str(budget_usd),
            "CC_IDLE_STOP": str(IDLE_STOP), "CC_ARM": arm, "CC_SPLIT": split, "PYTHONPATH": repo, "DISABLE_AUTOUPDATER": "1", "IS_SANDBOX": "1",
            # A submission takes up to 15 minutes; the Bash tool's default timeout is 2.
            "BASH_DEFAULT_TIMEOUT_MS": str(20 * 60_000), "BASH_MAX_TIMEOUT_MS": str(30 * 60_000),
            # The CLI lets an agent end its turn after 9 Stop-hook blocks in a row, ending the run before its
            # budget (smoke/ar-mh-01). Each block is a model call, so the budget still bounds the loop.
            "CLAUDE_CODE_STOP_HOOK_BLOCK_CAP": "100000"}


# --- the record -------------------------------------------------------------------

def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_manifest(run: Path) -> dict:
    return json.loads((run / "manifest.json").read_text())


def write_manifest(run: Path, manifest: dict) -> None:
    path = run / "manifest.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.rename(path)


def json_lines(path: Path) -> list[dict]:
    """The complete lines of a JSONL file; a copy taken while the run writes may end mid-line."""
    entries = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            entries.append(json.loads(line))
        except ValueError:
            pass
    return entries


def cli_results(run: Path) -> list[dict]:
    """The CLI's closing `result` line of each session: its own cost, turns, and why it ended."""
    path = run / "log" / "stream.jsonl"
    results = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("type") == "result":
            results.append({key: entry.get(key) for key in ("subtype", "is_error", "num_turns", "duration_ms",
                                                            "total_cost_usd", "stop_reason", "result")})
    return results


def summarize(run: Path, budget_usd: float) -> dict:
    """What the run's files say after it ended."""
    every = [json.loads(path.read_text()) for path in sorted((run / "work" / "submissions").glob("*.json"))]
    starting = [s["fitness"] for s in every if s.get("starting")]
    submissions = [s for s in every if not s.get("starting")]
    # Like ShinkaEvolve's best, which counts its seed: a run that never beats the seed reports the seed.
    valid = [s["fitness"] for s in every if s.get("fitness")]
    cpu_path = run / "log" / "cpu.jsonl"
    tool_calls = json_lines(cpu_path)
    tool_cpu = [call["cpu_seconds"] for call in tool_calls if call.get("cpu_seconds") is not None]
    sessions = cli_results(run)
    costs = meter.summary(run / "claude")
    budget_file = run / "log" / "budget.json"
    return {
        "submissions": len(submissions), "starting_fitness": starting[0] if starting else None,
        "best_fitness": max(valid, default=None),
        "scoring_failures": sum(1 for s in submissions if s.get("container_died")),
        "cost_usd": costs["cost_usd"], "budget_usd": budget_usd,
        "over_budget_usd": round(max(costs["cost_usd"] - budget_usd, 0.0), 6),
        # By a hook (budget.json); error_max_budget_usd: the CLI's --max-budget-usd, used up to smoke/ar-mh-04.
        "stopped_by_budget": budget_file.exists() or any(s["subtype"] == "error_max_budget_usd" for s in sessions),
        "stopped_by_idle": (run / "log" / "idle.json").exists(),
        "model_calls": costs["calls"], "models": costs["models"],
        "cli_cost_usd": round(sum(s["total_cost_usd"] or 0 for s in sessions), 6), "sessions": sessions,
        "tool_calls": len(tool_calls), "tool_cpu_seconds": round(sum(tool_cpu), 1),
        "scoring_cpu_seconds": round(sum(v or 0 for s in every for v in (s.get("cpu_seconds") or {}).values()), 1),
        "cpus": sorted({json.dumps(s["cpu"], sort_keys=True) for s in every if s.get("cpu")}),
        "images": sorted({s["image_id"] for s in every if s.get("image_id")}),
    }


def index_row(run: Path, manifest: dict, summary: dict) -> str:
    best = summary["best_fitness"]
    # Only smoke runs cc-mh-11 and 12 have a brief variant (orchestrator, subagents).
    method = "Claude Code" + (f" ({manifest['brief_variant']})" if manifest.get("brief_variant") else "")
    return (f"| {run.parent.name}/{run.name} | {method} | {manifest['arm']} | {manifest['split']} "
            f"| {summary['submissions']} | {'' if best is None else f'{best:.4f}'} | {summary['cost_usd']:.2f} "
            f"| {manifest['commit'][:7]} | {manifest['ended'][:10]} |\n")


def update_index(run: Path, row: str) -> None:
    """Add the run's row to runs/README.md, or replace it after a resume."""
    index = run.parent.parent / "README.md"
    lines = index.read_text().splitlines(keepends=True) if index.exists() else [INDEX_HEADER]
    start = f"| {run.parent.name}/{run.name} |"
    lines = [line for line in lines if not line.startswith(start)] + [row]
    index.write_text("".join(lines))


def bundle_work(run: Path) -> None:
    """Keep the agent's repository as work/work.bundle (`git clone work.bundle` restores it), so the
    outer repo can commit work/'s files: a nested .git makes it store a pointer, and the agent's
    .gitignore (in the bundle) would hide scratch/'s scripts. Skipped when work/ has no .git."""
    work = run / "work"
    if not (work / ".git").is_dir():
        return
    temporary = work / "work.bundle.tmp"
    git(work, "bundle", "create", "-q", str(temporary.resolve()), "--all")
    temporary.rename(work / "work.bundle")
    shutil.rmtree(work / ".git")
    (work / ".gitignore").unlink(missing_ok=True)


def finish(run: Path) -> dict:
    manifest = read_manifest(run)
    bundle_work(run)
    summary = summarize(run, manifest["budget_usd"])
    manifest.update(ended=now(), summary=summary)
    write_manifest(run, manifest)
    update_index(run, index_row(run, manifest, summary))
    return summary


# --- Modal ------------------------------------------------------------------------

def run_volume(run: Path) -> str:
    """The run's own volume, so an agent can't read the runs beside it."""
    return f"bloom-run-{run.parent.name}-{run.name}"


def volume_name(run: Path) -> str:
    return read_manifest(run).get("volume", RUNS_VOLUME)


def volume_path(run: Path) -> str:
    """The run dir's path inside its volume, which the sandbox mounts at /runs."""
    return f"/{run.parent.name}/{run.name}"


def image():
    import modal
    return (modal.Image.debian_slim(python_version="3.12")
            .apt_install("git", "curl", "ca-certificates", "procps")
            .run_commands(f"curl -fsSL https://claude.ai/install.sh | bash -s {CLI_VERSION}",
                          "ln -s /root/.local/bin/claude /usr/local/bin/claude",
                          "git config --global user.name claude-code",
                          "git config --global user.email claude-code@localhost")
            .uv_sync()
            .env({"DISABLE_AUTOUPDATER": "1"})
            # Last, so the layers above stay those of the runs before it (final/cc-mh-03 and earlier).
            .apt_install("earlyoom")
            # Only what the agent runs: the submit command and its scorer client, and the hooks.
            .add_local_file(ROOT / "methods" / "feedback.py", "/repo/methods/feedback.py")
            .add_local_file(ROOT / "methods" / "cost.py", "/repo/methods/cost.py")
            .add_local_file(HERE / "submit.py", "/repo/methods/claude_code/submit.py")
            .add_local_file(HERE / "hooks.py", "/repo/methods/claude_code/hooks.py")
            .add_local_file(HERE / "meter.py", "/repo/methods/claude_code/meter.py")
            .add_local_file(ROOT / "cloud" / "client.py", "/repo/cloud/client.py"))


def modal_token() -> dict:
    """The local Modal token, which submit.py needs to score from the sandbox. It reaches the whole
    workspace, not only the scorer; the brief forbids using anything else (chosen over building a
    scoped scoring endpoint)."""
    import modal.config
    config = modal.config.config
    return {"MODAL_TOKEN_ID": config.get("token_id"), "MODAL_TOKEN_SECRET": config.get("token_secret")}


def upload_run_dir(run: Path) -> None:
    import modal
    volume = modal.Volume.from_name(volume_name(run), create_if_missing=True, version=2)
    with volume.batch_upload() as batch:
        batch.put_directory(str(run), volume_path(run))


# What status reads: the transcripts (cost), the logs and the scores. scratch/ can hold gigabytes of
# the agent's cached data (smoke/cc-mh-11), and work/'s .git is bundled only by finish.
STATUS_PARTS = ("claude", "log", "work/submissions")


def download_parts(run: Path, parts: tuple[str, ...]) -> None:
    """Copy these folders of the run dir back from the volume, each over its local copy."""
    with tempfile.TemporaryDirectory() as temporary:
        for part in parts:
            target = Path(temporary) / part.replace("/", "_")
            target.mkdir()
            subprocess.run(["modal", "volume", "get", "--force", volume_name(run), f"{volume_path(run)}/{part}",
                            str(target)], check=True)
            copied = target / Path(part).name
            if copied.exists():
                shutil.rmtree(run / part, ignore_errors=True)
                shutil.copytree(copied, run / part, symlinks=True)


# Of work/scratch/ only the agent's scripts and notes come back: its data (pickles, arrays) ran to 10 GB in
# smoke/cc-mh-11 and 250 MB in cc-mh-10, and the outer repo would commit it once finish drops .gitignore.
# No *.log: a script's output. What the agent read of it is in the transcript (final/cc-mh-01 left out
# only the per-cell lines of its sweep logs, which it filtered out itself).
# The root .gitignore keeps the same files.
SCRATCH_KEPT = (".py", ".txt", ".md")


def scratch_data(relative: str) -> bool:
    """Whether a path in the run dir is a file of work/scratch/ that stays on the volume."""
    return relative.startswith("work/scratch/") and not relative.endswith(SCRATCH_KEPT)


def remote_files(run: Path) -> list[str]:
    """The run dir's files on its volume, as paths relative to the run dir."""
    import modal
    from modal.volume import FileEntryType
    prefix = volume_path(run).lstrip("/") + "/"
    entries = modal.Volume.from_name(volume_name(run)).listdir(volume_path(run), recursive=True)
    return sorted(entry.path.removeprefix(prefix) for entry in entries if entry.type == FileEntryType.FILE)


def download_run_dir(run: Path) -> None:
    """Copy work/, claude/ and log/ back from the volume, over the local ones, without scratch/'s data."""
    import modal
    volume = modal.Volume.from_name(volume_name(run))
    with tempfile.TemporaryDirectory() as temporary:
        copied = Path(temporary)

        def fetch(relative: str) -> None:
            target = copied / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as file:
                for chunk in volume.read_file(f"{volume_path(run)}/{relative}"):
                    file.write(chunk)

        wanted = [relative for relative in remote_files(run)
                  if relative.split("/")[0] in ("work", "claude", "log") and not scratch_data(relative)]
        # One request per file, about half a second each: in parallel, or a run's 200 files take minutes.
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(fetch, wanted))
        for name in ("work", "claude", "log"):
            if (copied / name).exists():
                shutil.rmtree(run / name, ignore_errors=True)
                shutil.copytree(copied / name, run / name, symlinks=True)


def remove_scratch_data(run: Path) -> list[str]:
    """Delete scratch/'s data files from the volume, once the run has ended (resume still needs them)."""
    import modal
    volume = modal.Volume.from_name(volume_name(run))
    removed = [relative for relative in remote_files(run) if scratch_data(relative)]
    for relative in removed:
        volume.remove_file(f"{volume_path(run)}/{relative}")
    return removed


def start_sandbox(run: Path, manifest: dict, resume: bool) -> str:
    import modal
    remote = f"/runs{volume_path(run)}"
    environment = agent_environment(remote, "/repo", manifest["arm"], manifest["split"], manifest["budget_usd"])
    # The watchdog only here: earlyoom is Linux-only, and a local run has no memory limit.
    command = (f"{WATCHDOG} >> {shlex.quote(remote)}/log/earlyoom.txt 2>&1 & "
               + agent_command(remote, "/repo", "python", manifest["model"], resume))
    app = modal.App.lookup(APP, create_if_missing=True)
    sandbox = modal.Sandbox.create(
        "bash", "-c", command, app=app, image=image(), env=environment, name=run.name,
        secrets=[modal.Secret.from_name("claude-oauth"), modal.Secret.from_dict(modal_token())],
        volumes={"/runs": modal.Volume.from_name(volume_name(run), version=2),
                 "/data": modal.Volume.from_name(AGENT_VOLUME).with_mount_options(read_only=True)},
        timeout=SANDBOX_HOURS * 3600, cpu=SANDBOX_CPU, memory=SANDBOX_MEMORY, workdir=f"{remote}/work")
    return sandbox.object_id


# --- running ----------------------------------------------------------------------

def check_run_name(run: Path) -> str:
    match = RUN_NAME.fullmatch(run.name)
    if not match or run.parent.name not in ("smoke", "final"):
        sys.exit(f"name the run dir runs/<smoke|final>/cc-<{'|'.join(ARMS)}>-<nn>, not {run}")
    return ARMS[match[1]]


def start(run: Path, model: str, budget_usd: float, split: str, local: bool) -> None:
    arm = check_run_name(run)
    if run.exists():
        sys.exit(f"{run} exists; a run number is never reused")
    data_dir = f"{os.environ['BLOOM_DATA'] if local else '/data'}/{data_folder(arm, split)}"
    write_run_dir(run, arm, data_dir)
    # Scored before the agent starts, as ShinkaEvolve scores its seed first.
    starting_fitness = score_starting_program(run / "work", arm, split)
    python = sys.executable if local else "python"
    (run / "log" / "settings.json").write_text(json.dumps(settings(python), indent=1))
    # No seed: the agent's sampling can't be seeded.
    manifest = {"run": f"{run.parent.name}/{run.name}", "method": "claude_code", "arm": arm, "split": split,
                "model": model, "effort": EFFORT, "budget_usd": budget_usd, "idle_stop": IDLE_STOP,
                "cli_version": CLI_VERSION,
                "disallowed_tools": DISALLOWED_TOOLS, "data_dir": data_dir,
                "commit": git(ROOT, "rev-parse", "HEAD"), "uncommitted": git(ROOT, "status", "--short").splitlines(),
                "starting_fitness": starting_fitness, "started": now(), "where": "local" if local else "modal"}
    if local:
        write_manifest(run, manifest)
        run_locally(run, manifest, resume=False)
        print(json.dumps(finish(run), indent=1))
        return
    manifest.update(volume=run_volume(run),
                    sandbox={"cpu": SANDBOX_CPU, "memory_mib": SANDBOX_MEMORY, "hours": SANDBOX_HOURS})
    write_manifest(run, manifest)
    upload_run_dir(run)
    manifest["sandbox"]["ids"] = [start_sandbox(run, manifest, resume=False)]
    write_manifest(run, manifest)
    print(f"started sandbox {manifest['sandbox']['ids'][-1]}; follow it with: "
          f"uv run python -m methods.claude_code.run status {run}")


def run_locally(run: Path, manifest: dict, resume: bool) -> None:
    """The agent on this machine, for tests: the same command and environment as in the sandbox."""
    environment = {**os.environ, **agent_environment(str(run.resolve()), str(ROOT), manifest["arm"],
                                                      manifest["split"], manifest["budget_usd"])}
    command = agent_command(str(run.resolve()), str(ROOT), sys.executable, manifest["model"], resume)
    subprocess.run(["bash", "-c", command], env=environment, check=False)


def describe(line: str) -> str | None:
    """One line of the CLI's stream-json output, shortened for a person watching."""
    try:
        entry = json.loads(line)
    except ValueError:
        return None
    kind, message = entry.get("type"), entry.get("message") or {}
    shown = []
    if kind == "assistant":
        for block in message.get("content") or []:
            if block.get("type") == "text" and block["text"].strip():
                shown.append(f"agent: {block['text'].strip()[:500]}")
            elif block.get("type") == "tool_use":
                tool_input = block.get("input") or {}
                detail = tool_input.get("command") or tool_input.get("file_path") or json.dumps(tool_input)[:200]
                shown.append(f"  {block['name']}: {str(detail)[:300]}")
    elif kind == "user":
        for block in message.get("content") or [] if isinstance(message.get("content"), list) else []:
            if block.get("type") == "tool_result":
                content = block.get("content")
                text = content if isinstance(content, str) else " ".join(
                    part.get("text", "") for part in content or [] if isinstance(part, dict))
                shown.append("    -> " + text.strip().replace("\n", "\n       ")[:800])
    elif kind == "result":
        shown.append(f"== session ended: {entry.get('subtype')}, CLI cost ${entry.get('total_cost_usd') or 0:.4f}")
    return "\n".join(shown) or None


def watch(manifest: dict) -> None:
    """Follow the agent's output in the sandbox, from the start. Ctrl-C stops watching, not the run."""
    import modal
    sandbox = modal.Sandbox.from_id(manifest["sandbox"]["ids"][-1])
    stream = f"/runs/{manifest['run']}/log/stream.jsonl"
    process = sandbox.exec("bash", "-c", f"touch {stream}; tail -n +1 -F {stream}")
    for line in process.stdout:
        text = describe(line)
        if text:
            print(text, flush=True)


def sandbox_state(manifest: dict) -> str:
    import modal
    sandbox = modal.Sandbox.from_id(manifest["sandbox"]["ids"][-1])
    code = sandbox.poll()
    return "running" if code is None else f"ended with exit code {code}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("start", "status", "watch", "finish", "stop", "resume"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", choices=MODELS, default="claude-opus-5-5")
    parser.add_argument("--budget", type=float, help="USD at API list prices, methods/cost.py (default 5); "
                        "with resume, the run's new total budget")
    parser.add_argument("--split", choices=("train", "dev"), default="train", help="dev: check the wiring only")
    parser.add_argument("--local", action="store_true", help="run on this machine, for tests")
    args = parser.parse_args()
    run = args.run

    if args.action == "start":
        return start(run, args.model, 5.0 if args.budget is None else args.budget, args.split, args.local)
    manifest = read_manifest(run)
    if args.action == "watch":
        watch(manifest)
    elif args.action == "status":
        # A finished run is read as it is: a download would put work/.git back over its bundle (smoke/cc-mh-07).
        if manifest.get("ended"):
            state = f"finished {manifest['ended']}"
        else:
            if manifest["where"] == "modal":
                download_parts(run, STATUS_PARTS)
            state = sandbox_state(manifest)
        summary = summarize(run, manifest["budget_usd"])
        print(f"{state} (sandbox {manifest['sandbox']['ids'][-1]}); spent ${summary['cost_usd']:.4f} of "
              f"${manifest['budget_usd']:.2f}; {summary['submissions']} submissions, best {summary['best_fitness']}")
        for path in sorted((run / "work" / "submissions").glob("*.json")):
            record = json.loads(path.read_text())
            print(f"{path.stem}  {record.get('note', '')}")
    elif args.action == "stop":
        import modal
        modal.Sandbox.from_id(manifest["sandbox"]["ids"][-1]).terminate()
        download_run_dir(run)
        print(json.dumps(finish(run), indent=1))
        print(f"removed from the volume: {remove_scratch_data(run)}")
    elif args.action == "finish":
        if manifest["where"] == "modal":
            if sandbox_state(manifest) == "running":
                sys.exit("the sandbox is still running: wait, or use stop")
            download_run_dir(run)
        print(json.dumps(finish(run), indent=1))
        if manifest["where"] == "modal":
            print(f"removed from the volume: {remove_scratch_data(run)}")
    elif args.action == "resume":
        if manifest["where"] == "modal" and sandbox_state(manifest) == "running":
            sys.exit("the sandbox is still running")
        if manifest["where"] == "modal":
            download_run_dir(run)
        budget_usd = manifest["budget_usd"] if args.budget is None else args.budget
        if budget_usd - meter.spent(run / "claude") <= 0:
            sys.exit("the budget is spent")
        manifest.pop("ended", None)
        # The code may have changed since the start (final/cc-mh-02 resumed with the memory watchdog).
        resumed = {"started": now(), "commit": git(ROOT, "rev-parse", "HEAD"),
                   "uncommitted": git(ROOT, "status", "--short").splitlines()}
        if budget_usd != manifest["budget_usd"]:
            # A new budget (smoke/cc-mh-16 got $5 more): the earlier budget stop moves into this record,
            # so log/budget.json, and with it stopped_by_budget, is only ever about the last stop.
            resumed["budget_usd"] = {"from": manifest["budget_usd"], "to": budget_usd}
            stop = run / "log" / "budget.json"
            if stop.exists():
                resumed["budget_stop"] = json.loads(stop.read_text())
                stop.unlink()
                if manifest["where"] == "modal":
                    import modal
                    modal.Volume.from_name(volume_name(run)).remove_file(f"{volume_path(run)}/log/budget.json")
            manifest["budget_usd"] = budget_usd
        manifest.setdefault("resumes", []).append(resumed)
        if manifest["where"] == "local":
            run_locally(run, manifest, resume=True)
            print(json.dumps(finish(run), indent=1))
        else:
            manifest["sandbox"]["ids"].append(start_sandbox(run, manifest, resume=True))
            write_manifest(run, manifest)
            print(f"resumed in sandbox {manifest['sandbox']['ids'][-1]}")


if __name__ == "__main__":
    main()
