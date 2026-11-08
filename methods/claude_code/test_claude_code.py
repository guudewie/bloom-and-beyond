"""Tests of the Claude Code method, without Modal or a Claude login.

The end-to-end test runs `run.py start --local` on the Military history dev sample, with a fake
`claude` on the PATH that behaves like the CLI where it matters here: it writes each model call to a
transcript, runs the hooks around each tool call and at the end of a turn, and obeys their answers.
Its first tool call is a real submission, scored locally.

Run, from the repo root:
  uv run --with pytest python -m pytest methods/claude_code
In a worktree, set BLOOM_DATA to the main checkout's data/.
"""
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from methods.claude_code import hooks, meter, run
from methods.cost import call_cost

ROOT = Path(__file__).resolve().parents[2]

# Sonnet: 2 input, 10,000 1-hour writes, 50,000 reads, 2,000 output tokens.
USAGE = {"input_tokens": 2, "cache_creation_input_tokens": 10_000, "cache_read_input_tokens": 50_000,
         "output_tokens": 2_000, "cache_creation": {"ephemeral_1h_input_tokens": 10_000, "ephemeral_5m_input_tokens": 0}}
CALL_USD = (2 * 2.00 + 10_000 * 4.00 + 50_000 * 0.10 + 2_000 * 10.00) / 1e6  # 0.065004

FAKE_CLAUDE = r'''#!/usr/bin/env python3
"""Like `claude -p ... --output-format stream-json`: one model call per step, each written to the
transcript. Steps 0, 1, 3, 4, ... call a tool (the first one submits); step 2, 5, ... ends the turn.
Hooks run as the settings say, and their answers are obeyed."""
import json, os, subprocess, sys, uuid
from pathlib import Path

if "--version" in sys.argv:
    print("0.0.0 (fake)"); sys.exit(0)
argv = sys.argv[1:]
Path(os.environ["FAKE_CLAUDE_ARGV"]).write_text(json.dumps({"argv": argv, "cwd": os.getcwd(),
    "environment": {k: v for k, v in os.environ.items() if k.startswith(("CC_", "CLAUDE", "BASH_"))}}))
settings = json.loads(Path(argv[argv.index("--settings") + 1]).read_text())["hooks"]
usage = json.loads(os.environ["FAKE_USAGE"])
session = uuid.uuid4().hex
transcript = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "work" / f"{session}.jsonl"
transcript.parent.mkdir(parents=True, exist_ok=True)
call_usd = float(os.environ["FAKE_CALL_USD"])

def hook(event, payload):
    answers = []
    for group in settings.get(event, []):
        for h in group["hooks"]:
            out = subprocess.run(h["command"], shell=True, input=json.dumps({"hook_event_name": event, **payload}),
                                 capture_output=True, text=True, check=True).stdout
            answers.append(json.loads(out or "{}"))
    return answers

def finish(subtype, spent):
    print(json.dumps({"type": "result", "subtype": subtype, "is_error": False, "num_turns": step + 1,
                      "total_cost_usd": spent}), flush=True)
    sys.exit(0)

spent = 0.0
for step in range(100):
    message_id = f"msg_{session}_{step}"
    uses_tool = step % 3 != 2
    for block in ("thinking", "tool_use" if uses_tool else "text"):  # one entry per content block, same usage
        with open(transcript, "a") as f:
            f.write(json.dumps({"type": "assistant", "timestamp": "t", "message": {
                "id": message_id, "model": "claude-sonnet-5-5", "usage": usage, "content": [{"type": block}]}}) + "\n")
    spent += call_usd
    print(json.dumps({"type": "assistant", "message": {"id": message_id}}), flush=True)
    if uses_tool:
        command = (f"{sys.executable} -m methods.claude_code.submit --note first" if step == 0 else
                   "echo 'print(1)' > scratch/probe.py && echo 'x' > scratch/cache.bin && git add -A && "
                   "git -c user.name=a -c user.email=a@b commit -qm 'agent commit'" if step == 1 else "echo hi")
        payload = {"tool_name": "Bash", "tool_use_id": f"toolu_{step}", "tool_input": {"command": command}}
        hook("PreToolUse", payload)
        subprocess.run(command, shell=True, check=False, stdout=sys.stderr)
        if any(a.get("continue") is False for a in hook("PostToolUse", payload)):
            finish("success", spent)
    elif not any(a.get("decision") == "block" for a in hook("Stop", {"stop_hook_active": True})):
        finish("success", spent)
finish("error_max_turns", spent)
'''


def write_transcript(folder: Path, entries: list[dict]) -> None:
    path = folder / "projects" / "p" / "s.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))


def assistant(message_id: str, usage: dict, model: str = "claude-sonnet-5-5") -> dict:
    return {"type": "assistant", "message": {"id": message_id, "model": model, "usage": usage}}


# --- the meter ----------------------------------------------------------------------

def test_the_meter_counts_each_call_once_at_t10_prices(tmp_path):
    write_transcript(tmp_path, [assistant("a", USAGE), assistant("a", USAGE), {"type": "user"},
                                assistant("b", USAGE), assistant("x", {"output_tokens": 5}, "<synthetic>")])
    resumed = tmp_path / "projects" / "p" / "resumed.jsonl"  # a resumed session repeats earlier calls
    resumed.write_text(json.dumps(assistant("a", USAGE)) + "\n" + '{"type": "assistant", "mess')
    assert meter.spent(tmp_path) == pytest.approx(2 * CALL_USD)
    assert call_cost("claude-sonnet-5-5", USAGE) == pytest.approx(CALL_USD)
    summary = meter.summary(tmp_path)
    assert summary["calls"] == 2
    assert summary["models"]["claude-sonnet-5-5"]["tokens"] == {
        "input_tokens": 4, "cache_write_1h": 20_000, "cache_write_5m": 0, "cache_read_input_tokens": 100_000,
        "output_tokens": 4_000}


def test_the_meter_prices_writes_by_ttl_and_reads_subagent_transcripts(tmp_path):
    usage = {"input_tokens": 0, "cache_creation_input_tokens": 1_000_000, "output_tokens": 0,
             "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 1_000_000}}
    path = tmp_path / "projects" / "p" / "session" / "subagents" / "agent-1.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(assistant("c", usage, "claude-opus-5-5")) + "\n")
    assert meter.spent(tmp_path) == pytest.approx(5.00)


# --- the hooks ----------------------------------------------------------------------

@pytest.fixture
def hook_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CC_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("CC_BUDGET_USD", str(2.5 * CALL_USD))
    stat_file = tmp_path / "stat"
    monkeypatch.setenv("CC_PROC_STAT", str(stat_file))
    return tmp_path, stat_file


def test_the_post_hook_stops_the_session_once_the_budget_is_spent(hook_env):
    tmp_path, stat_file = hook_env
    event = {"tool_name": "Bash", "tool_use_id": "t1", "tool_input": {"command": "python x.py"}}
    for calls, expected_stop in ((2, False), (3, True)):
        write_transcript(tmp_path / "claude", [assistant(f"m{i}", USAGE) for i in range(calls)])
        stat_file.write_text("cpu  100 0 50 9999 0 0 0 0 0 0\n")
        hooks.before_tool(event)
        stat_file.write_text(f"cpu  {100 + 300} 0 {50 + 100} 9999 0 0 0 0 0 0\n")
        answer = hooks.after_tool(event)
        assert (answer.get("continue") is False) == expected_stop
    assert "budget spent" in answer["stopReason"]
    assert json.loads((tmp_path / "log" / "budget.json").read_text())["spent_usd"] == pytest.approx(3 * CALL_USD, abs=1e-6)
    records = [json.loads(line) for line in (tmp_path / "log" / "cpu.jsonl").read_text().splitlines()]
    assert [r["cpu_seconds"] for r in records] == [4.0, 4.0] and records[0]["command"] == "python x.py"


def test_the_stop_hook_sends_the_agent_back_until_the_budget_is_spent(hook_env):
    tmp_path, _ = hook_env
    write_transcript(tmp_path / "claude", [assistant("m0", USAGE)])
    answer = hooks.at_stop({})
    assert answer["decision"] == "block" and "CLAUDE.md" in answer["reason"] and "$" not in answer["reason"]
    assert "Don't summarize or report" in answer["reason"] and "out of ideas" not in answer["reason"]
    write_transcript(tmp_path / "claude", [assistant(f"m{i}", USAGE) for i in range(3)])
    assert hooks.at_stop({}) == {}
    assert json.loads((tmp_path / "log" / "budget.json").read_text())["spent_usd"] == pytest.approx(3 * CALL_USD, abs=1e-6)


# --- the run dir --------------------------------------------------------------------

def test_the_brief_is_filled_in_for_every_arm():
    for arm in run.ARMS.values():
        folder = f"/data/{run.data_folder(arm, 'train')}"
        text = run.brief_text(arm, folder)
        assert not any(field in text for field in ("{task}", "{data_dir}", "{partitions", "{unit}"))
        assert "THE PROGRAM: THREE FUNCTIONS" in text and f"`{folder}`" in text
        # The goal and the rules, never a workflow: no loop, log or push to keep going.
        assert not any(word in text for word in ("results.tsv", "NEVER STOP", "keep-or-revert", "git restore", "loop"))
        # An open goal and no reporting: a goal of beating the seed ends the work once it is beaten (smoke/cc-mh-07).
        assert "highest-scoring summary" in text and "scores higher than the starting program" not in text
        # No finish line, and ending a turn doesn't end the run (smoke/cc-mh-09 stopped to wrap up).
        assert "No score is high enough to stop at" in text and "ending your turn included" in text


def test_a_brief_variant_appends_its_section():
    folder = f"/data/{run.data_folder('military_history', 'train')}"
    plain = run.brief_text("military_history", folder)
    orchestrator = run.brief_text("military_history", folder, "orchestrator")
    assert "## Your role" not in plain and orchestrator.startswith(plain.rstrip("\n"))
    assert "orchestrator" in orchestrator and "--program" in orchestrator
    subagents = run.brief_text("military_history", folder, "subagents")
    assert subagents.startswith(plain.rstrip("\n")) and "subagents (the Agent tool) if you need them" in subagents


def test_the_agent_studies_the_partitions_it_is_scored_on():
    assert run.data_folder("military_history", "train") == "wikipedia/partitions_250kb/military_history_train"
    assert run.data_folder("wikipedia", "train") == "wikipedia/partitions_250kb/evolution_wikipedia"
    assert run.data_folder("military_history", "dev") == "wikipedia/partitions_250kb/dev_military_history"


def test_a_run_name_is_checked_and_never_reused(tmp_path):
    with pytest.raises(SystemExit):
        run.check_run_name(tmp_path / "runs" / "smoke" / "sh-mh-01")
    assert run.check_run_name(tmp_path / "runs" / "final" / "cc-py-03") == "python"


# --- end to end ---------------------------------------------------------------------

@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    binary = folder / "claude"
    binary.write_text(FAKE_CLAUDE)
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CLAUDE_ARGV", str(tmp_path / "argv.json"))
    monkeypatch.setenv("FAKE_USAGE", json.dumps(USAGE))
    monkeypatch.setenv("FAKE_CALL_USD", str(CALL_USD))
    monkeypatch.setenv("CC_SCORER", "local")
    return tmp_path


def test_a_local_run_stops_at_its_budget_and_is_recorded(fake_claude):
    runs = fake_claude / "runs"
    run_dir = runs / "smoke" / "cc-mh-01"
    budget = 3.5 * CALL_USD  # the 4th call crosses it, and its tool call's hook ends the session
    result = subprocess.run([sys.executable, "-m", "methods.claude_code.run", "start", str(run_dir), "--local",
                             "--split", "dev", "--budget", str(budget)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    seen = json.loads((fake_claude / "argv.json").read_text())
    argv = seen["argv"]
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5" and argv[argv.index("--effort") + 1] == "medium"
    assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
    assert set(argv[argv.index("--disallowed-tools") + 1].split(",")) == {"WebFetch", "WebSearch"}  # subagents are on
    assert "--max-budget-usd" not in argv  # the CLI would show the agent its budget (smoke/ar-mh-03)
    assert Path(seen["cwd"]) == (run_dir / "work").resolve()
    assert int(seen["environment"]["CLAUDE_CODE_STOP_HOOK_BLOCK_CAP"]) >= 1000
    assert seen["environment"]["CC_SPLIT"] == "dev" and seen["environment"]["CLAUDE_CONFIG_DIR"].endswith("/claude")

    manifest = json.loads((run_dir / "manifest.json").read_text())
    summary = manifest["summary"]
    assert summary["model_calls"] == 4 and summary["stopped_by_budget"]
    assert summary["cost_usd"] == pytest.approx(4 * CALL_USD, abs=1e-6)
    assert summary["over_budget_usd"] == pytest.approx(0.5 * CALL_USD, abs=1e-6)
    assert summary["cli_cost_usd"] == pytest.approx(summary["cost_usd"], abs=1e-6)
    # The starting program is scored before the agent starts and isn't counted as the agent's submission.
    assert summary["submissions"] == 1 and summary["best_fitness"] > 0.4
    assert summary["starting_fitness"] > 0.4 and manifest["starting_fitness"] == summary["starting_fitness"]
    starting = [json.loads(path.read_text()) for path in (run_dir / "work" / "submissions").glob("*.json")]
    assert sum(1 for s in starting if s.get("starting")) == 1 and len(starting) == 2
    assert summary["tool_calls"] == 3
    assert manifest["model"] == "claude-sonnet-5-5" and manifest["budget_usd"] == budget

    work = run_dir / "work"
    assert (work / "CLAUDE.md").exists() and not (work / "results.tsv").exists() and '"""' not in (work / "summary.py").read_text()[:5]
    # The agent's repository is kept as a bundle, so the outer repo can commit the run dir's files.
    assert not (work / ".git").exists()
    clone = fake_claude / "clone"
    subprocess.run(["git", "clone", "-q", str(work / "work.bundle"), str(clone)], check=True)
    log = subprocess.run(["git", "-C", str(clone), "log", "--format=%s"], capture_output=True, text=True).stdout
    assert log.splitlines() == ["agent commit", "score the starting program", "start from the tuned seed"]
    outer = fake_claude / "outer"
    shutil.copytree(run_dir, outer / "runs" / "smoke" / run_dir.name)
    shutil.copy(ROOT / ".gitignore", outer / ".gitignore")
    subprocess.run(["git", "init", "-q", str(outer)], check=True)
    seen = subprocess.run(["git", "-C", str(outer), "status", "--porcelain", "--untracked-files=all"],
                          capture_output=True, text=True).stdout
    for name in ("work.bundle", "CLAUDE.md", "summary.py", "scratch/probe.py"):
        assert f"runs/smoke/cc-mh-01/work/{name}\n" in seen
    assert "/submissions/" in seen and "scratch/cache.bin" not in seen
    index = (runs / "README.md").read_text()
    assert "| smoke/cc-mh-01 | Claude Code | military_history | dev | 1 |" in index

    with pytest.raises(subprocess.CalledProcessError):  # a run dir is never reused
        subprocess.run([sys.executable, "-m", "methods.claude_code.run", "start", str(run_dir), "--local"],
                       cwd=ROOT, check=True, capture_output=True)


def test_a_budget_crossed_by_a_call_without_a_tool_ends_at_the_stop_hook(fake_claude):
    run_dir = fake_claude / "runs" / "smoke" / "cc-mh-02"
    budget = 2.5 * CALL_USD  # the 3rd call crosses it and ends the turn without a tool
    result = subprocess.run([sys.executable, "-m", "methods.claude_code.run", "start", str(run_dir), "--local",
                             "--split", "dev", "--budget", str(budget)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    summary = json.loads((run_dir / "manifest.json").read_text())["summary"]
    assert summary["model_calls"] == 3 and summary["stopped_by_budget"]
    assert summary["over_budget_usd"] == pytest.approx(0.5 * CALL_USD, abs=1e-6)


def test_each_run_gets_its_own_volume(tmp_path):
    run_dir = tmp_path / "runs" / "final" / "cc-py-03"
    assert run.run_volume(run_dir) == "bloom-run-final-cc-py-03"
    run_dir.mkdir(parents=True)
    run.write_manifest(run_dir, {"volume": run.run_volume(run_dir)})
    assert run.volume_name(run_dir) == "bloom-run-final-cc-py-03"
    run.write_manifest(run_dir, {})  # runs up to smoke/ar-mh-04 share bloom-runs
    assert run.volume_name(run_dir) == run.RUNS_VOLUME


def test_only_scratch_data_stays_on_the_volume():
    assert run.scratch_data("work/scratch/parts.pkl")
    assert run.scratch_data("work/scratch/cache/x.npy")
    assert not run.scratch_data("work/scratch/sim.py")
    assert not run.scratch_data("work/scratch/notes.md")
    assert not run.scratch_data("work/scratch/sweep.log")
    assert not run.scratch_data("work/parts.pkl")
    assert not run.scratch_data("log/stream.jsonl")


def test_the_stop_hook_ends_the_run_after_idle_rounds_in_a_row(hook_env, monkeypatch):
    tmp_path, stat_file = hook_env
    monkeypatch.setenv("CC_IDLE_STOP", "3")
    write_transcript(tmp_path / "claude", [assistant("m0", USAGE)])
    stat_file.write_text("cpu  100 0 50 9999 0 0 0 0 0 0\n")
    event = {"tool_name": "Bash", "tool_use_id": "t1", "tool_input": {"command": "ls"}}
    hooks.after_tool(event)
    assert hooks.at_stop({})["decision"] == "block"  # worked since the start: not idle
    assert hooks.at_stop({})["decision"] == "block"  # idle 1
    assert hooks.at_stop({})["decision"] == "block"  # idle 2
    hooks.after_tool(event)  # a tool call resets the count
    for _ in range(3):
        assert hooks.at_stop({})["decision"] == "block"  # 0, 1, 2
    assert hooks.at_stop({}) == {}  # 3 in a row: the run ends
    assert json.loads((tmp_path / "log" / "idle.json").read_text())["idle_rounds"] == 3
    assert not (tmp_path / "log" / "budget.json").exists()
