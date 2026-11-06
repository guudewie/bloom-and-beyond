"""Tests of the ShinkaEvolve method, without Modal, a Claude login or Gemini.

The end-to-end test runs real Shinka and the real scorer on the Military history dev sample, with a
fake `claude` on the PATH that answers with the current program plus a comment. It takes a few minutes.

Run, from the repo root:
  uv run --with pytest python -m pytest methods/shinka
In a worktree, set BLOOM_DATA, and PYTHONPATH to a checkout with baselines/ while T6 isn't merged.
"""
import json
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from methods import feedback
from methods.cost import call_cost
from methods.shinka import evaluate, proxy, run

ROOT = Path(__file__).resolve().parents[2]

FAKE_CLAUDE = r'''#!/usr/bin/env python3
"""Answers like `claude -p --output-format json`. FAKE_CLAUDE_FAIL_FIRST is the first call's error."""
import json, os, re, sys, uuid
from pathlib import Path

if sys.argv[1:2] == ["auth"]:
    sys.exit(0)
if "--version" in sys.argv:
    print("0.0.0 (fake)")
    sys.exit(0)
folder = Path(os.environ["FAKE_CLAUDE_DIR"])
prompt = sys.stdin.read()
number = len(list(folder.glob("call_*.json")))
(folder / f"call_{number}.json").write_text(json.dumps({
    "argv": sys.argv[1:], "prompt": prompt, "cwd": os.getcwd(),
    "environment": {name: value for name, value in os.environ.items() if name.startswith(("CLAUDE", "ANTHROPIC"))}}))
if number == 0 and os.environ.get("FAKE_CLAUDE_FAIL_FIRST"):
    print(json.dumps({"is_error": True, "result": os.environ["FAKE_CLAUDE_FAIL_FIRST"]}))
    sys.exit(1)
program = re.search(r"```python\n(.*?)```", prompt, re.S)
code = program[1] if program else "# EVOLVE-BLOCK-START\n# EVOLVE-BLOCK-END\n"
code = code.replace("# EVOLVE-BLOCK-END", f"# variant {uuid.uuid4().hex}\n# EVOLVE-BLOCK-END")
answer = f"<NAME>\nvariant\n</NAME>\n\n<DESCRIPTION>\nA comment.\n</DESCRIPTION>\n\n<CODE>\n```python\n{code}```\n</CODE>"
print(json.dumps({"is_error": False, "subtype": "success", "num_turns": 1, "total_cost_usd": 0.01, "result": answer,
                  "usage": {"input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 50,
                            "output_tokens": 30}}))
'''


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    folder = tmp_path / "fake_claude"
    folder.mkdir()
    binary = folder / "claude"
    binary.write_text(FAKE_CLAUDE)
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CLAUDE_DIR", str(folder))
    return folder


MODELS = {"claude-sonnet-5-5": {"effort": "medium", "timeout": 30}}
# The fake's usage at Sonnet's prices: 2 uncached, 100 written (1-hour), 50 read, 30 out.
FAKE_CALL_USD = (2 * 2.00 + 100 * 4.00 + 50 * 0.10 + 30 * 10.00) / 1e6


def post(port: int, body: dict) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode())
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def call(port: int) -> dict:
    return post(port, {"model": "claude-sonnet-5-5", "temperature": 0.5, "max_tokens": 10, "messages": [
        {"role": "system", "content": "the system message"}, {"role": "user", "content": "the prompt"}]})


def test_a_call_runs_the_cli_as_a_plain_model_and_is_recorded(tmp_path, fake_claude, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must not reach the CLI")
    monkeypatch.setenv("CLAUDECODE", "1")
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    answer = call(port)

    assert answer["choices"][0]["message"]["content"].startswith("<NAME>")
    assert answer["usage"] == {"prompt_tokens": 152, "completion_tokens": 30, "total_tokens": 182,
                               "cost_usd": pytest.approx(FAKE_CALL_USD)}

    seen = json.loads((fake_claude / "call_0.json").read_text())
    argv = seen["argv"]
    assert seen["prompt"] == "the prompt"
    assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--setting-sources") + 1] == ""
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5" and argv[argv.index("--effort") + 1] == "medium"
    assert argv[argv.index("--system-prompt") + 1] == "the system message"
    assert "--no-session-persistence" in argv and "--strict-mcp-config" in argv
    assert not Path(seen["cwd"]).exists(), "the call's empty temp dir is gone"
    assert "ANTHROPIC_API_KEY" not in seen["environment"] and "CLAUDECODE" not in seen["environment"]

    record = json.loads(next((tmp_path / "llm_calls").glob("*.json")).read_text())
    assert record["system_message"] == "the system message" and record["user_message"] == "the prompt"
    assert record["reasoning_effort"] == "medium" and record["extra"]["total_cost_usd"] == 0.01
    assert record["usage"]["cache_creation_input_tokens"] == 100 and record["usage"]["cache_read_input_tokens"] == 50
    assert record["cost_usd"] == pytest.approx(FAKE_CALL_USD)


def test_a_call_is_priced_per_token_type_as_the_cli_prices_it():
    # A Sonnet call of runs/smoke/sh-mh-01, whose total_cost_usd was 0.070928.
    usage = {"input_tokens": 2, "cache_creation_input_tokens": 5296, "cache_read_input_tokens": 0, "output_tokens": 4974,
             "cache_creation": {"ephemeral_1h_input_tokens": 5296, "ephemeral_5m_input_tokens": 0}}
    assert call_cost("claude-sonnet-5-5", usage) == pytest.approx(0.070928)
    # Writes by TTL, reads at Opus's $0.20.
    usage = {"input_tokens": 0, "cache_creation_input_tokens": 3_000_000, "cache_read_input_tokens": 1_000_000,
             "output_tokens": 0, "cache_creation": {"ephemeral_1h_input_tokens": 1_000_000,
                                                    "ephemeral_5m_input_tokens": 2_000_000}}
    assert call_cost("claude-opus-5-5", usage) == pytest.approx(8.00 + 2 * 5.00 + 0.20)
    assert call_cost("claude-opus-5-5", None) == 0.0, "a call that failed before the model answered"


def test_the_meter_counts_calls_and_embeddings_and_resumes_from_the_files(tmp_path, fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_FAIL_FIRST", "API Error: 500")
    meter = proxy.Meter(tmp_path)
    port = proxy.serve(MODELS, tmp_path / "llm_calls", meter=meter)
    with pytest.raises(urllib.error.HTTPError):
        call(port)
    call(port)
    meter.add_embedding(0.0002)
    assert meter.total == pytest.approx(FAKE_CALL_USD + 0.0002), "the failed call has no usage, so cost nothing"
    assert proxy.Meter(tmp_path).total == pytest.approx(meter.total)
    assert proxy.spent(tmp_path)["embeddings_usd"] == pytest.approx(0.0002)


def test_a_call_waits_at_the_usage_limit_and_is_recorded_once(tmp_path, fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_FAIL_FIRST", "You've hit your limit")
    monkeypatch.setattr(proxy, "LIMIT_RETRY_SECONDS", 0.01)
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    assert call(port)["choices"][0]["message"]["content"].startswith("<NAME>")
    assert len(list(fake_claude.glob("call_*.json"))) == 2
    assert len(list((tmp_path / "llm_calls").glob("*.json"))) == 1


def test_a_long_wait_at_the_limit_ends_in_an_error_that_shinka_retries(tmp_path, fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_FAIL_FIRST", "You've hit your limit")
    monkeypatch.setattr(proxy, "LIMIT_WAIT_SECONDS", 0)
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    with pytest.raises(urllib.error.HTTPError, match="502"):
        call(port)
    record = json.loads(next((tmp_path / "llm_calls").glob("*.json")).read_text())
    assert record["response"] == "" and "limit" in record["extra"]["error_text"]
    assert call(port)["choices"][0]["message"]["content"]


def test_any_other_error_does_not_wait(tmp_path, fake_claude):
    (fake_claude / "claude").write_text("#!/bin/sh\necho '{\"is_error\": true, \"result\": \"API Error: 500\"}'\n")
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    with pytest.raises(urllib.error.HTTPError, match="502"):
        call(port)


def test_a_stuck_call_times_out(tmp_path, fake_claude):
    (fake_claude / "claude").write_text("#!/bin/sh\nsleep 30\n")
    port = proxy.serve({"claude-sonnet-5-5": {"effort": "medium", "timeout": 1}}, tmp_path / "llm_calls")
    with pytest.raises(urllib.error.HTTPError, match="502"):
        call(port)
    record = json.loads(next((tmp_path / "llm_calls").glob("*.json")).read_text())
    assert "timed out" in record["extra"]["error_text"] and record["duration_s"] < 10


SEED = '''"""The seed's docstring.

Second paragraph.
"""
import math


def build(text):
    return b""


def may_contain(summary, query):
    return math.inf > 0
'''


def test_the_initial_program_is_the_seed_without_its_docstring_inside_the_markers():
    program = run.initial_program(SEED)
    assert program.startswith("# EVOLVE-BLOCK-START\nimport math\n")
    assert program.endswith("return math.inf > 0\n# EVOLVE-BLOCK-END\n")
    assert "docstring" not in program
    namespace = {}
    exec(program, namespace)
    assert namespace["build"](b"text") == b"" and namespace["may_contain"](b"", b"q")


VALID = {"fitness": 0.4757, "sound": True, "error": None, "violations": 0, "probe_violations": 0,
         "over_answer_limit": False, "pruning_ratio": 0.443, "shared_summary_bytes": 69260, "shared_charge_bytes": 10,
         "summary_budget_bytes": 6240, "largest_summary_bytes": 6240, "answer_cpu_seconds": 26.1, "train_seconds": 7.6,
         "config": {"answer_limit_core_seconds": 150, "train_timeout_seconds": 600},
         "cells": {"6/absent": {"potential_share": 0.817, "pruning_ratio": 0.817, "pruning_potential": 1.0},
                   "16/common": {"potential_share": 0.173, "pruning_ratio": 0.097, "pruning_potential": 0.576}}}


def test_the_feedback_of_a_valid_program():
    assert feedback.feedback_text(VALID).splitlines() == [
        "valid: score 0.4757, pruning 44.3% of partitions",
        "budget: shared summary 69,260 bytes, charging 10 bytes per partition, so each summary may be 6,240 bytes; "
        "largest summary 6,240 bytes",
        "time: answering 26.1 of 150 core-seconds; training 7.6 of 600 seconds",
        "score per query length (bytes) and selectivity group:",
        "length/group    score  pruned%  potential%",
        "6/absent        0.817     81.7       100.0",
        "16/common       0.173      9.7        57.6",
    ]


@pytest.mark.parametrize("changes, first_line", [
    ({"fitness": 0.0, "sound": False, "violations": 3, "probe_violations": 2},
     "UNSOUND, scores 0: 5 partition/query pairs were skipped although the partition contains the query"),
    ({"fitness": 0.0, "over_answer_limit": True, "answer_cpu_seconds": 200.0},
     "TOO SLOW, scores 0: answering took 200.0 core-seconds, over the 150-second limit"),
    ({"fitness": 0.0, "sound": False, "error": "ValueError: boom"}, "INVALID, scores 0: ValueError: boom"),
])
def test_the_feedback_says_why_a_program_is_invalid(changes, first_line):
    assert feedback.feedback_text({**VALID, **changes}).splitlines()[0] == first_line


@pytest.mark.parametrize("result", [
    {"arm": "military_history", "split": "train", "fitness": 0.0, "sound": False, "container_died": True, "error": "died"},
    {"fitness": 0.0, "sound": False, "error": "crashed", "violations": None, "probe_violations": None,
     "summary_budget_bytes": None, "answer_cpu_seconds": None, "cells": None, "over_answer_limit": False,
     "config": VALID["config"]},
])
def test_a_program_that_fails_early_still_gets_feedback_and_metrics(result):
    metrics = evaluate.metrics_of(result)
    assert metrics["combined_score"] == 0.0 and metrics["public"] == {}
    assert "INVALID, scores 0" in metrics["text_feedback"] and "not reached" in metrics["text_feedback"]
    assert not evaluate.is_valid(result)
    json.dumps(metrics)


def test_validity_and_what_the_model_sees_next_to_the_score():
    metrics = evaluate.metrics_of(VALID)
    assert evaluate.is_valid(VALID) and not evaluate.is_valid({**VALID, "over_answer_limit": True})
    assert metrics["combined_score"] == 0.4757
    assert metrics["public"] == {"pruning_ratio": 0.443, "shared_summary_bytes": 69260.0,
                                 "largest_summary_bytes": 6240.0, "answer_core_seconds": 26.1}


def test_a_scoring_failure_is_retried_and_finally_raised(monkeypatch):
    monkeypatch.setattr(evaluate.time, "sleep", lambda seconds: None)
    calls = []

    def flaky(program, arm, split):
        calls.append(program)
        if len(calls) < 3:
            raise ConnectionError("lost")
        return VALID

    assert evaluate.score_with_retries(flaky, "program.py", "military_history", "train") == VALID
    assert len(calls) == 3

    def broken(program, arm, split):
        raise ConnectionError("lost")

    with pytest.raises(ConnectionError):
        evaluate.score_with_retries(broken, "program.py", "military_history", "train")


def test_a_run_name_gives_the_arm_and_the_seed():
    name = run.RUN_NAME.fullmatch("sh-py-07")
    assert run.ARMS[name[1]] == "python" and int(name[2]) == 7
    assert run.RUN_NAME.fullmatch("cc-mh-01") is None


def test_the_index_has_one_row_per_run(tmp_path):
    folder = tmp_path / "smoke" / "sh-mh-01"
    run.update_index(folder, "| smoke/sh-mh-01 | first |\n")
    run.update_index(folder.with_name("sh-mh-02"), "| smoke/sh-mh-02 | other |\n")
    run.update_index(folder, "| smoke/sh-mh-01 | resumed |\n")
    lines = (tmp_path / "README.md").read_text().splitlines()
    assert lines[-2:] == ["| smoke/sh-mh-02 | other |", "| smoke/sh-mh-01 | resumed |"]
    assert sum("smoke/sh-mh-01" in line for line in lines) == 1


def test_stopping_a_run_ends_its_model_call_and_records_the_run(tmp_path, fake_claude):
    pytest.importorskip("baselines.grid_search", reason="needs T6")
    data = Path(os.environ.get("BLOOM_DATA", ROOT / "data"))
    if not (data / "wikipedia" / "queries_dev").exists():
        pytest.skip("needs the dev sample")
    pid_file = fake_claude / "pid"
    (fake_claude / "claude").write_text(f"""#!/bin/sh
case "$1" in auth|--version) exit 0 ;; esac
echo $$ > {pid_file}
exec sleep 600
""")
    config = yaml.safe_load((ROOT / "methods/shinka/config.yaml").read_text())
    config["evo"].update(embedding_model=None, novelty_llm_models=None, patch_types=["full"], patch_type_probs=[1.0])
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    folder = tmp_path / "smoke" / "sh-mh-04"
    process = subprocess.Popen([sys.executable, "-m", "methods.shinka.run", str(folder), "--config", str(config_path),
                                "--split", "dev", "--scorer", "local", "--generations", "2"], cwd=ROOT)
    try:
        deadline = time.time() + 300
        while not pid_file.exists() and time.time() < deadline:
            time.sleep(1)
        assert pid_file.exists(), "the seed was scored and a proposal started"
        claude = int(pid_file.read_text())
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=60) == 128 + signal.SIGTERM

        time.sleep(1)
        with pytest.raises(ProcessLookupError):
            os.kill(claude, 0)
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["ended"] and manifest["summary"]["programs"] == 1
        assert "smoke/sh-mh-04" in (tmp_path / "README.md").read_text()
    finally:
        process.kill()


def test_a_whole_run_on_the_dev_sample(tmp_path, fake_claude):
    pytest.importorskip("baselines.grid_search", reason="needs T6")
    data = Path(os.environ.get("BLOOM_DATA", ROOT / "data"))
    if not (data / "wikipedia" / "queries_dev").exists():
        pytest.skip("needs the dev sample")

    config = yaml.safe_load((ROOT / "methods/shinka/config.yaml").read_text())
    config["evo"].update(embedding_model=None, novelty_llm_models=None, patch_types=["full"], patch_type_probs=[1.0])
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    folder = tmp_path / "smoke" / "sh-mh-03"
    environment = {**os.environ, "FAKE_CLAUDE_FAIL_FIRST": "API Error: 500"}

    command = [sys.executable, "-m", "methods.shinka.run", str(folder), "--config", str(config_path),
               "--split", "dev", "--scorer", "local", "--generations", "2"]
    subprocess.run(command, cwd=ROOT, env=environment, check=True, timeout=900)

    manifest = json.loads((folder / "manifest.json").read_text())
    summary = manifest["summary"]
    assert manifest["arm"] == "military_history" and manifest["seed"] == 3 and len(manifest["commit"]) == 40
    assert summary["programs"] == 2 and summary["scoring_failures"] == 0
    assert summary["failed_model_calls"] == 1 and summary["model_calls"] == 2, "Shinka retried the failed call"
    assert (folder / "shinka" / "gen_1" / "main.py").exists()
    assert "EVOLVE-BLOCK-START" in (folder / "task" / "initial.py").read_text()

    seed, candidate = [json.loads((folder / "shinka" / f"gen_{g}" / "results" / "metrics.json").read_text())
                       for g in (0, 1)]
    assert seed["combined_score"] > 0.3 and seed["private"]["sound"]
    assert candidate["combined_score"] == seed["combined_score"], "a comment doesn't change what a program prunes"
    assert (folder / "shinka" / "gen_1" / "results" / "correct.json").read_text().count("true") == 1

    # Shinka's own cost of the program is the call's cost per token type, as the meter has it.
    database = sqlite3.connect(folder / "shinka" / "programs.sqlite")
    metadata = json.loads(database.execute("SELECT metadata FROM programs WHERE generation = 1").fetchone()[0])
    database.close()
    assert metadata["api_costs"] == pytest.approx(FAKE_CALL_USD)
    assert summary["cost_usd"] == pytest.approx(FAKE_CALL_USD, abs=1e-4) and manifest["budget_usd"] == 5.0

    prompt = json.loads((fake_claude / "call_1.json").read_text())
    assert "valid: score" in prompt["prompt"] and "6/absent" in prompt["prompt"]
    system = prompt["argv"][prompt["argv"].index("--system-prompt") + 1]
    assert "WikiProject Military history" in system and "{task}" not in system and "{" not in system.split("TASK")[0]

    assert "smoke/sh-mh-03" in (tmp_path / "smoke" / ".." / "README.md").resolve().read_text()

    # Resumed up to one more program, reusing the proxy's port.
    subprocess.run([sys.executable, "-m", "methods.shinka.run", str(folder), "--resume", "--scorer", "local",
                    "--generations", "3"], cwd=ROOT, env=environment, check=True, timeout=900)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["summary"]["programs"] == 3 and len(manifest["resumes"]) == 1
    assert (tmp_path / "README.md").read_text().count("smoke/sh-mh-03") == 1


def test_a_run_stops_starting_proposals_at_its_budget(tmp_path, fake_claude):
    pytest.importorskip("baselines.grid_search", reason="needs T6")
    data = Path(os.environ.get("BLOOM_DATA", ROOT / "data"))
    if not (data / "wikipedia" / "queries_dev").exists():
        pytest.skip("needs the dev sample")

    config = yaml.safe_load((ROOT / "methods/shinka/config.yaml").read_text())
    config["evo"].update(embedding_model=None, novelty_llm_models=None, patch_types=["full"], patch_type_probs=[1.0])
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    folder = tmp_path / "smoke" / "sh-mh-05"
    budget = 1.5 * FAKE_CALL_USD  # reached by the second call
    subprocess.run([sys.executable, "-m", "methods.shinka.run", str(folder), "--config", str(config_path),
                    "--split", "dev", "--scorer", "local", "--generations", "20", "--budget", str(budget)],
                   cwd=ROOT, check=True, timeout=1200)

    manifest = json.loads((folder / "manifest.json").read_text())
    summary = manifest["summary"]
    calls = summary["model_calls"]
    assert manifest["budget_usd"] == pytest.approx(budget)
    assert 2 <= calls <= 3, "two calls reach the budget; a proposal already started may add one"
    assert summary["programs"] == calls + 1, "the seed and one program per call"
    assert summary["cost_usd"] == pytest.approx(calls * FAKE_CALL_USD, abs=1e-4)
    assert summary["over_budget_usd"] == pytest.approx(calls * FAKE_CALL_USD - budget, abs=1e-4)
    assert yaml.safe_load((folder / "shinka.yaml").read_text())["evo"]["max_api_costs"] == pytest.approx(budget)
