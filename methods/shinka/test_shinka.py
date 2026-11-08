"""Tests of the ShinkaEvolve method, without Modal, an API key or Gemini.

The model calls go to a fake Messages API on 127.0.0.1 (FakeAPI), which streams like the real one and
answers with the current program plus a comment, or, on the CLI route, to a fake `claude` on the PATH
(fake_cli). The end-to-end tests run real Shinka and the real scorer on the Military history dev
sample, through the API route. They take a few minutes.

Run, from the repo root:
  BLOOM_DATA=$PWD/data PYTHONPATH=. uv run --with pytest python -m pytest methods/shinka
"""
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from methods import feedback
from methods.cost import call_cost
from methods.shinka import evaluate, proxy, run

ROOT = Path(__file__).resolve().parents[2]

# What every fake answer used: 2 uncached, 100 written to the 5-minute cache, 50 read, 30 out of which
# 10 thinking.
FAKE_USAGE = {"input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 50,
              "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 0},
              "output_tokens": 30, "output_tokens_details": {"thinking_tokens": 10}}
FAKE_CALL_USD = (2 * 2.00 + 100 * 2.50 + 50 * 0.10 + 30 * 10.00) / 1e6


class FakeAPI:
    """A Messages API that streams. `script` says how each next call goes; an empty script answers.
    Steps: "answer", "max_tokens", ("status", code), "hang" (starts, then pings until the client
    leaves, which sets `left`), "silent" (sends nothing)."""

    def __init__(self):
        self.requests: list[dict] = []
        self.script: list = []
        self.left = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                step = fake.script.pop(0) if fake.script else "answer"
                if isinstance(step, tuple):
                    return self.error(step[1])
                if step == "silent":
                    time.sleep(30)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if step == "hang":
                    self.event("message_start", {"type": "message_start", "message": fake.message(body)})
                    try:
                        while True:
                            time.sleep(0.2)
                            self.event("ping", {"type": "ping"})
                    except OSError:
                        fake.left.set()
                    return
                for event in fake.events(body, "end_turn" if step == "answer" else step):
                    self.event(event["type"], event)

            def event(self, name: str, data: dict) -> None:
                self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()

            def error(self, status: int) -> None:
                kind = {429: "rate_limit_error", 529: "overloaded_error", 400: "invalid_request_error"}.get(status, "api_error")
                data = json.dumps({"type": "error", "error": {"type": kind, "message": f"fake {status}"}}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("retry-after", "0")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    @staticmethod
    def message(body: dict) -> dict:
        return {"id": f"msg_{uuid.uuid4().hex}", "type": "message", "role": "assistant", "model": body["model"],
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {**FAKE_USAGE, "output_tokens": 1}}

    @staticmethod
    def answer(prompt: str) -> str:
        program = re.search(r"```python\n(.*?)```", prompt, re.S)
        code = program[1] if program else "# EVOLVE-BLOCK-START\n# EVOLVE-BLOCK-END\n"
        code = code.replace("# EVOLVE-BLOCK-END", f"# variant {uuid.uuid4().hex}\n# EVOLVE-BLOCK-END")
        return f"<NAME>\nvariant\n</NAME>\n\n<DESCRIPTION>\nA comment.\n</DESCRIPTION>\n\n<CODE>\n```python\n{code}```\n</CODE>"

    def events(self, body: dict, stop_reason: str) -> list[dict]:
        return [
            {"type": "message_start", "message": self.message(body)},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Add a comment."}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta",
                                                                  "text": self.answer(body["messages"][0]["content"])}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
             "usage": {"output_tokens": 30, "output_tokens_details": {"thinking_tokens": 10}}},
            {"type": "message_stop"},
        ]


@pytest.fixture
def fake_api(monkeypatch):
    fake = FakeAPI()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", fake.url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    yield fake
    fake.server.shutdown()


MODELS = {"claude-sonnet-5-5": {"effort": "medium", "max_tokens": 64000, "timeout": 30, "cache": "5m"},
          "claude-haiku-5-5": {"effort": "low", "max_tokens": 16000, "timeout": 30, "cache": "none"}}


def post(port: int, body: dict) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode())
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def call(port: int, model: str = "claude-sonnet-5-5") -> dict:
    return post(port, {"model": model, "temperature": 0.5, "max_tokens": 10, "messages": [
        {"role": "system", "content": "the system message"}, {"role": "user", "content": "the prompt"}]})


def records(folder: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]


def test_a_call_goes_to_the_api_with_its_settings_and_is_recorded(tmp_path, fake_api):
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    answer = call(port)

    assert answer["choices"][0]["message"]["content"].startswith("<NAME>")
    assert answer["usage"] == {"prompt_tokens": 152, "completion_tokens": 30, "total_tokens": 182,
                               "cost_usd": pytest.approx(FAKE_CALL_USD)}

    sent = fake_api.requests[0]
    assert sent["model"] == "claude-sonnet-5-5" and sent["stream"] is True
    assert sent["max_tokens"] == 64000 and "temperature" not in sent, "Shinka's limit and temperature are ignored"
    assert sent["thinking"]["type"] == "adaptive" and sent["output_config"] == {"effort": "medium"}
    assert sent["system"] == [{"type": "text", "text": "the system message",
                               "cache_control": {"type": "ephemeral", "ttl": "5m"}}]
    assert sent["messages"] == [{"role": "user", "content": "the prompt"}]

    [record] = records(tmp_path / "llm_calls")
    assert record["system_message"] == "the system message" and record["user_message"] == "the prompt"
    assert record["reasoning_effort"] == "medium" and record["reasoning"] == "Add a comment."
    assert record["usage"]["cache_creation"]["ephemeral_5m_input_tokens"] == 100
    assert record["usage"]["output_tokens"] == 30 and record["usage"]["output_tokens_details"]["thinking_tokens"] == 10
    assert record["extra"]["stop_reason"] == "end_turn" and record["extra"]["cache"] == "5m"
    assert record["cost_usd"] == pytest.approx(FAKE_CALL_USD)


def test_a_model_without_cache_sends_a_plain_system_message(tmp_path, fake_api):
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    call(port, "claude-haiku-5-5")
    sent = fake_api.requests[0]
    assert sent["system"] == [{"type": "text", "text": "the system message"}]
    assert sent["output_config"] == {"effort": "low"} and sent["max_tokens"] == 16000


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


def test_a_cut_off_answer_is_paid_recorded_and_an_error(tmp_path, fake_api):
    fake_api.script = ["max_tokens"]
    meter = proxy.Meter(tmp_path)
    port = proxy.serve(MODELS, tmp_path / "llm_calls", meter=meter)
    with pytest.raises(urllib.error.HTTPError, match="502"):
        call(port)
    call(port)
    meter.add_embedding(0.0002)

    failed, answered = records(tmp_path / "llm_calls")
    assert failed["response"] == "" and failed["extra"]["stop_reason"] == "max_tokens"
    assert failed["extra"]["partial_response"].startswith("<NAME>") and failed["cost_usd"] == pytest.approx(FAKE_CALL_USD)
    assert answered["response"].startswith("<NAME>")
    assert meter.total == pytest.approx(2 * FAKE_CALL_USD + 0.0002), "the cut-off call was paid for"
    assert proxy.Meter(tmp_path).total == pytest.approx(meter.total)
    assert proxy.spent(tmp_path)["embeddings_usd"] == pytest.approx(0.0002)


@pytest.mark.parametrize("status", [429, 529, 500])
def test_a_rate_limited_or_overloaded_call_is_tried_again_and_recorded_once(tmp_path, fake_api, monkeypatch, status):
    fake_api.script = [("status", status), ("status", status)]
    monkeypatch.setattr(proxy, "BACKOFF_SECONDS", (0.01,))
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    assert call(port)["choices"][0]["message"]["content"].startswith("<NAME>")
    assert len(fake_api.requests) == 3
    assert len(records(tmp_path / "llm_calls")) == 1


def test_a_long_rate_limit_ends_in_an_error_that_shinka_retries(tmp_path, fake_api, monkeypatch):
    fake_api.script = [("status", 429)]
    monkeypatch.setattr(proxy, "RETRY_SECONDS", 0)
    monkeypatch.setattr(proxy, "BACKOFF_SECONDS", (0.01,))
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    with pytest.raises(urllib.error.HTTPError, match="502"):
        call(port)
    [record] = records(tmp_path / "llm_calls")
    assert record["response"] == "" and record["usage"] is None and record["cost_usd"] == 0
    assert record["extra"]["error"]["status"] == 429
    assert call(port)["choices"][0]["message"]["content"]


def test_a_bad_request_is_not_tried_again(tmp_path, fake_api):
    fake_api.script = [("status", 400)]
    port = proxy.serve(MODELS, tmp_path / "llm_calls")
    with pytest.raises(urllib.error.HTTPError, match="502"):
        call(port)
    assert len(fake_api.requests) == 1


def test_a_stuck_call_times_out(tmp_path, fake_api):
    fake_api.script = ["silent"]
    port = proxy.serve({"claude-sonnet-5-5": {**MODELS["claude-sonnet-5-5"], "timeout": 1}}, tmp_path / "llm_calls")
    with pytest.raises(urllib.error.HTTPError, match="502"):
        call(port)
    [record] = records(tmp_path / "llm_calls")
    assert "timed out" in record["extra"]["error_text"] and record["duration_s"] < 10
    assert len(fake_api.requests) == 1, "a timeout may have been paid for, so it isn't tried again here"


# --- the CLI route ------------------------------------------------------------------

# What every fake CLI answer used: no caching, as with DISABLE_PROMPT_CACHING=1.
CLI_USAGE = {"input_tokens": 5000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
             "output_tokens": 2000, "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0}}
CLI_CALL_USD = (5000 * 4.00 + 2000 * 20.00) / 1e6  # at Opus's prices

FAKE_CLAUDE = r'''#!PYTHON
"""A fake claude CLI. Logs each call to calls.jsonl next to it; script.json says how the next call goes:
"answer", "error", "limit" or "hang"."""
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1:] in (["auth", "status"], ["--version"]):
    print("9.9.9 (Claude Code)")
    sys.exit(0)
script_path = os.path.join(here, "script.json")
script = json.load(open(script_path)) if os.path.exists(script_path) else []
step = script.pop(0) if script else "answer"
json.dump(script, open(script_path, "w"))
prompt = sys.stdin.read()
with open(os.path.join(here, "calls.jsonl"), "a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "stdin": prompt, "cwd_files": os.listdir("."),
                          "cwd": os.getcwd(), "env": dict(os.environ)}) + "\n")
if step == "hang":
    time.sleep(60)
usage = USAGE
results = {
    "answer": {"type": "result", "subtype": "success", "is_error": False, "result": "the answer", "num_turns": 1,
               "total_cost_usd": USD, "usage": usage, "modelUsage": {"claude-opus-5-5": {}}},
    "error": {"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "it broke",
              "usage": usage, "total_cost_usd": USD},
    "limit": {"type": "result", "subtype": "success", "is_error": True, "result": "You've hit your limit"},
}
print(json.dumps(results[step]))
'''


class FakeCLI:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir()
        path = folder / "claude"
        path.write_text(FAKE_CLAUDE.replace("PYTHON", sys.executable).replace("USAGE", repr(CLI_USAGE))
                        .replace("USD", repr(CLI_CALL_USD)))
        path.chmod(0o755)

    def script(self, *steps: str) -> None:
        (self.folder / "script.json").write_text(json.dumps(list(steps)))

    def calls(self) -> list[dict]:
        path = self.folder / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    fake = FakeCLI(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{fake.folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a key the CLI must not see")
    monkeypatch.setenv("CLAUDECODE", "1")  # as when started from a Claude Code session
    monkeypatch.setenv("DISABLE_PROMPT_CACHING", "0")
    return fake


CLI_MODELS = {"claude-opus-5-5": {"route": "cli", "effort": "low", "timeout": 30, "cache": "none"},
              "claude-haiku-5-5": {"route": "cli", "effort": "low", "timeout": 30, "cache": "default"}}


def test_a_cli_call_runs_claude_as_a_plain_model_without_caching_and_is_recorded(tmp_path, fake_cli):
    port = proxy.serve(CLI_MODELS, tmp_path / "llm_calls")
    answer = call(port, "claude-opus-5-5")

    assert answer["choices"][0]["message"]["content"] == "the answer"
    assert answer["usage"] == {"prompt_tokens": 5000, "completion_tokens": 2000, "total_tokens": 7000,
                               "cost_usd": pytest.approx(CLI_CALL_USD)}
    [sent] = fake_cli.calls()
    argv = sent["argv"]
    assert argv[:2] == ["-p", "--tools"] and argv[2] == "", "no tools"
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in argv
    assert argv[argv.index("--setting-sources") + 1] == "" and argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5" and argv[argv.index("--effort") + 1] == "low"
    assert argv[argv.index("--system-prompt") + 1] == "the system message"
    assert sent["stdin"] == "the prompt" and sent["cwd_files"] == [], "only the prompt, from an empty dir"
    assert sent["env"]["DISABLE_PROMPT_CACHING"] == "1"
    assert "ANTHROPIC_API_KEY" not in sent["env"] and "CLAUDECODE" not in sent["env"]

    [record] = records(tmp_path / "llm_calls")
    assert record["backend"] == "cli" and record["reasoning_effort"] == "low" and record["reasoning"] == ""
    assert record["usage"] == CLI_USAGE and record["cost_usd"] == pytest.approx(CLI_CALL_USD)
    assert record["extra"]["total_cost_usd"] == pytest.approx(CLI_CALL_USD) and record["extra"]["cache"] == "none"
    assert record["extra"]["modelUsage"] == {"claude-opus-5-5": {}}


def test_a_cli_model_with_caching_leaves_the_cli_its_own(tmp_path, fake_cli):
    port = proxy.serve(CLI_MODELS, tmp_path / "llm_calls")
    call(port, "claude-haiku-5-5")
    [sent] = fake_cli.calls()
    assert "DISABLE_PROMPT_CACHING" not in sent["env"]


def test_each_model_goes_its_own_route(tmp_path, fake_api, fake_cli):
    models = {"claude-opus-5-5": CLI_MODELS["claude-opus-5-5"], "claude-sonnet-5-5": {**MODELS["claude-sonnet-5-5"], "route": "api"}}
    port = proxy.serve(models, tmp_path / "llm_calls")
    call(port, "claude-opus-5-5")
    call(port, "claude-sonnet-5-5")
    assert len(fake_cli.calls()) == 1 and [r["model"] for r in fake_api.requests] == ["claude-sonnet-5-5"]
    assert sorted(r["backend"] for r in records(tmp_path / "llm_calls")) == ["api", "cli"]


def test_a_failed_cli_call_is_paid_recorded_and_an_error(tmp_path, fake_cli):
    fake_cli.script("error")
    meter = proxy.Meter(tmp_path)
    port = proxy.serve(CLI_MODELS, tmp_path / "llm_calls", meter=meter)
    with pytest.raises(urllib.error.HTTPError, match="502"):
        call(port, "claude-opus-5-5")
    [record] = records(tmp_path / "llm_calls")
    assert record["response"] == "" and record["extra"]["error_text"] == "it broke"
    assert meter.total == pytest.approx(CLI_CALL_USD)


def test_a_cli_call_at_the_usage_limit_waits_and_is_recorded_once(tmp_path, fake_cli, monkeypatch):
    fake_cli.script("limit", "limit")
    monkeypatch.setattr(proxy, "LIMIT_RETRY_SECONDS", 0)
    port = proxy.serve(CLI_MODELS, tmp_path / "llm_calls")
    assert call(port, "claude-opus-5-5")["choices"][0]["message"]["content"] == "the answer"
    assert len(fake_cli.calls()) == 3 and len(records(tmp_path / "llm_calls")) == 1


def test_stopping_ends_the_cli_calls_in_flight(tmp_path, fake_cli):
    fake_cli.script("hang")
    port = proxy.serve(CLI_MODELS, tmp_path / "llm_calls")
    failed = []
    thread = threading.Thread(target=lambda: failed.append(pytest.raises(urllib.error.HTTPError, call, port, "claude-opus-5-5")))
    started = time.time()
    thread.start()
    while not fake_cli.calls() and time.time() - started < 20:
        time.sleep(0.1)
    proxy.stop_calls()
    thread.join(20)
    assert failed and time.time() - started < 30, "the call ended without waiting out the fake's minute"


def test_the_setup_needs_the_api_key_only_for_api_models(tmp_path, fake_cli, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setattr(run, "env_files", lambda: [tmp_path / ".env"])
    config = yaml.safe_load((ROOT / "methods/shinka/config.yaml").read_text())
    config["evo"].update(llm_models=["claude-opus-5-5"], novelty_llm_models=["claude-haiku-5-5"], embedding_model=None)
    config["models"].update(CLI_MODELS)
    assert run.routes(config) == {"cli"}
    run.check_setup(config, "local")

    config["evo"]["llm_models"] = ["claude-sonnet-5-5"]
    assert run.routes(config) == {"api", "cli"}
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        run.check_setup(config, "local")
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=from-the-file\n")
    run.check_setup(config, "local")
    assert os.environ["ANTHROPIC_API_KEY"] == "from-the-file"


def test_keys_are_also_looked_up_in_the_main_checkouts_env():
    files = run.env_files()
    assert files[0] == run.ROOT / ".env"
    assert all(path.name == ".env" for path in files) and len(files) in (1, 2)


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


def api_config(tmp_path: Path) -> Path:
    """The run's config through the API route: Sonnet, no novelty filter, full rewrites only, and two
    proposals at a time, so that the budget test knows how many calls can be in flight."""
    config = yaml.safe_load((ROOT / "methods/shinka/config.yaml").read_text())
    config["runner"] = {"max_evaluation_jobs": 1, "max_proposal_jobs": 2, "max_db_workers": 1}
    config["evo"].update(llm_models=["claude-sonnet-5-5"], embedding_model=None, novelty_llm_models=None,
                         patch_types=["full"], patch_type_probs=[1.0])
    assert config["models"]["claude-sonnet-5-5"]["route"] == "api"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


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


def test_a_proposal_shinka_gave_up_on_is_a_failed_proposal_not_a_program(tmp_path):
    shinka = tmp_path / "shinka"
    for generation, score in ((0, 0.4), (1, 0.5)):
        folder = shinka / f"gen_{generation}"
        (folder / "results").mkdir(parents=True)
        (folder / "main.py").write_text("")
        (folder / "results" / "metrics.json").write_text(json.dumps({"private": {"fitness": score}}))
    rejected = shinka / "gen_2"
    rejected.mkdir()
    (rejected / "main.py").write_text("")  # Shinka leaves the last attempt's code
    (rejected / "failure.json").write_text(json.dumps({"failure_stage": "novelty"}))
    (tmp_path / "llm_calls").mkdir()
    summary = run.summarize(tmp_path)
    assert summary["programs"] == 2 and summary["scoring_failures"] == 0
    assert summary["failed_proposals"] == {"novelty": 1} and summary["best_fitness"] == 0.5

def test_stopping_a_run_ends_its_model_call_and_records_the_run(tmp_path, fake_api):
    pytest.importorskip("baselines.grid_search", reason="needs T6")
    data = Path(os.environ.get("BLOOM_DATA", ROOT / "data"))
    if not (data / "wikipedia" / "queries_dev").exists():
        pytest.skip("needs the dev sample")
    fake_api.script = ["hang"]
    config_path = api_config(tmp_path)
    folder = tmp_path / "smoke" / "sh-mh-04"
    process = subprocess.Popen([sys.executable, "-m", "methods.shinka.run", str(folder), "--config", str(config_path),
                                "--split", "dev", "--scorer", "local", "--generations", "2"], cwd=ROOT)
    try:
        deadline = time.time() + 300
        while not fake_api.requests and time.time() < deadline:
            time.sleep(1)
        assert fake_api.requests, "the seed was scored and a proposal started"
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=60) == 128 + signal.SIGTERM
        assert fake_api.left.wait(10), "the call's connection was closed"
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["ended"] and manifest["summary"]["programs"] == 1
        assert "smoke/sh-mh-04" in (tmp_path / "README.md").read_text()
    finally:
        process.kill()


def test_a_whole_run_on_the_dev_sample(tmp_path, fake_api):
    pytest.importorskip("baselines.grid_search", reason="needs T6")
    data = Path(os.environ.get("BLOOM_DATA", ROOT / "data"))
    if not (data / "wikipedia" / "queries_dev").exists():
        pytest.skip("needs the dev sample")

    config_path = api_config(tmp_path)
    folder = tmp_path / "smoke" / "sh-mh-03"
    fake_api.script = ["max_tokens"]  # paid for, and retried by Shinka

    command = [sys.executable, "-m", "methods.shinka.run", str(folder), "--config", str(config_path),
               "--split", "dev", "--scorer", "local", "--generations", "2"]
    subprocess.run(command, cwd=ROOT, check=True, timeout=900)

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
    assert summary["cost_usd"] == pytest.approx(2 * FAKE_CALL_USD, abs=1e-4) and manifest["budget_usd"] == 5.0
    assert summary["tokens"]["claude-sonnet-5-5"]["thinking_tokens"] == 20 and summary["cli_cost_usd"] is None

    sent = fake_api.requests[1]
    prompt = sent["messages"][0]["content"]
    assert "valid: score" in prompt and "6/absent" in prompt
    system = sent["system"][0]["text"]
    assert "WikiProject Military history" in system and "{task}" not in system and "{" not in system.split("TASK")[0]

    assert "smoke/sh-mh-03" in (tmp_path / "smoke" / ".." / "README.md").resolve().read_text()

    # Resumed up to one more program, reusing the proxy's port.
    subprocess.run([sys.executable, "-m", "methods.shinka.run", str(folder), "--resume", "--scorer", "local",
                    "--generations", "3"], cwd=ROOT, check=True, timeout=900)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["summary"]["programs"] == 3 and len(manifest["resumes"]) == 1
    assert (tmp_path / "README.md").read_text().count("smoke/sh-mh-03") == 1


def test_a_run_stops_starting_proposals_at_its_budget(tmp_path, fake_api):
    pytest.importorskip("baselines.grid_search", reason="needs T6")
    data = Path(os.environ.get("BLOOM_DATA", ROOT / "data"))
    if not (data / "wikipedia" / "queries_dev").exists():
        pytest.skip("needs the dev sample")

    config_path = api_config(tmp_path)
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
