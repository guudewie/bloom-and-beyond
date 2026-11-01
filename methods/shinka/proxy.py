"""A local chat-completions endpoint that answers ShinkaEvolve's model calls through the Claude CLI.

Shinka reaches a model as `local/<model>@http://127.0.0.1:<port>/v1`, and sends it only the model,
messages, temperature, max_tokens and n. It has no way to set a reasoning effort, and its own
subscription route runs a CLI agent whose tools can read files. So every call goes through here:

- The call runs `claude -p` with the Claude login, as a plain model: no tools, MCP servers, slash
  commands or settings, from a new empty temp dir, and with Shinka's system message in place of
  Claude Code's. The model sees only the prompt, as through an API.
- Each model's effort and timeout come from `models:` in methods/shinka/config.yaml. The CLI takes
  no temperature or output limit, so Shinka's are ignored.
- Every call, failed ones too, is written to llm_calls/ as one JSON file: prompts, response, the
  token types the CLI reports (uncached input, cache writes by TTL, cache reads, output), its
  list-price cost and the duration. Cost is computed from these files, never from Shinka's database.
- A call that gives no answer returns an error, and Shinka retries it.
- At the usage limit a call waits instead, trying again every minute until the limit resets. Shinka
  uses up a generation for each proposal that keeps failing, so failing here would end the run with
  fewer programs. A wait stays under Shinka's 20-minute timeout, so it never abandons a request that
  would still be answered and paid for. After a wait of LIMIT_WAIT_SECONDS the call returns an error,
  Shinka retries and it waits again; its retries add up to about 15 hours for one proposal.

Listens on 127.0.0.1 only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LIMIT = re.compile(r"usage limit|limit reached|hit your limit|rate limit|resets", re.IGNORECASE)
LIMIT_WAIT_SECONDS = 18 * 60
LIMIT_RETRY_SECONDS = 60
RUNNING: set[subprocess.Popen] = set()  # the CLI processes in flight, which stop_calls() ends


def clean_environment() -> dict:
    """The environment of a call: no API key, which would bill per token instead of the login, and
    none of the variables of a Claude Code session this run may have been started from."""
    return {name: value for name, value in os.environ.items()
            if name != "ANTHROPIC_API_KEY" and (not name.startswith("CLAUDE") or name == "CLAUDE_CODE_OAUTH_TOKEN")}


def call_claude(model: str, effort: str, system: str, prompt: str, timeout: float) -> dict:
    """Run the CLI once. Returns its parsed JSON output; is_error is set if it gave no usable output."""
    command = ["claude", "-p", "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
               "--setting-sources", "", "--output-format", "json", "--no-session-persistence",
               "--model", model, "--effort", effort, "--system-prompt", system]
    with tempfile.TemporaryDirectory(prefix="shinka-claude-") as work:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, cwd=work, env=clean_environment())
        RUNNING.add(process)
        try:
            stdout, stderr = process.communicate(prompt, timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return {"is_error": True, "result": f"timed out after {timeout} s"}
        finally:
            RUNNING.discard(process)
    try:
        return {"exit_code": process.returncode, **json.loads(stdout)}
    except ValueError:
        return {"exit_code": process.returncode, "is_error": True, "result": (stdout + stderr)[-2000:]}


def stop_calls() -> None:
    """End the calls in flight. A CLI left running would go on using the subscription, unrecorded."""
    for process in list(RUNNING):
        process.kill()


def at_limit(result: dict) -> bool:
    return bool(result.get("is_error")) and (result.get("api_error_status") == 429
                                             or bool(LIMIT.search(str(result.get("result")))))


def call_claude_waiting_at_limit(model: str, effort: str, system: str, prompt: str, timeout: float) -> dict:
    """call_claude, holding the call while the account is at its usage limit. Those tries cost nothing."""
    give_up_at = time.time() + LIMIT_WAIT_SECONDS
    result = call_claude(model, effort, system, prompt, timeout)
    if at_limit(result):
        print(f"usage limit, {model} waits: {str(result.get('result'))[:200]}", flush=True)
    while at_limit(result) and time.time() < give_up_at:
        time.sleep(LIMIT_RETRY_SECONDS)
        result = call_claude(model, effort, system, prompt, timeout)
    return result


class Proxy:
    def __init__(self, models: dict, calls_dir: Path):
        self.models = models
        self.calls_dir = calls_dir
        self.calls_dir.mkdir(parents=True, exist_ok=True)

    def complete(self, body: dict) -> dict:
        """One call, in chat-completions format. Raises if the model gave no answer."""
        model, messages = body["model"], body["messages"]
        settings = self.models[model]
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        prompt = "\n\n".join(m["content"] for m in messages if m["role"] != "system")

        start = time.time()
        result = call_claude_waiting_at_limit(model, settings["effort"], system, prompt, settings["timeout"])
        duration = round(time.time() - start, 2)

        content = "" if result.get("is_error") else str(result.get("result") or "")
        usage = result.get("usage") or {}
        extra = {name: result.get(name) for name in ("exit_code", "subtype", "is_error", "num_turns", "total_cost_usd",
                                                     "modelUsage", "permission_denials", "api_error_status")}
        if not content.strip():
            extra["error_text"] = str(result.get("result"))[-2000:]
        self.write_call(model, settings["effort"], system, prompt, content, usage, extra, duration)
        if not content.strip():
            raise RuntimeError(f"claude gave no answer: {extra['error_text'][:500]}")

        input_tokens = sum(usage.get(name, 0) for name in ("input_tokens", "cache_read_input_tokens",
                                                           "cache_creation_input_tokens"))
        output_tokens = usage.get("output_tokens", 0)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens},
        }

    def write_call(self, model: str, effort: str, system: str, prompt: str, response: str, usage: dict,
                   extra: dict, duration: float) -> None:
        now = datetime.now(timezone.utc)
        call_id = uuid.uuid4().hex
        record = {"id": call_id, "timestamp": now.isoformat(), "model": model, "reasoning_effort": effort,
                  "duration_s": duration, "system_message": system, "user_message": prompt, "reasoning": "",
                  "response": response, "usage": usage or None, "extra": extra}
        path = self.calls_dir / f"{now.strftime('%Y%m%dT%H%M%S%f')}_{call_id}.json"
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.rename(path)


def handler(proxy: Proxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self.reply(404, {"error": {"message": f"no route {self.path}"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.reply(200, proxy.complete(body))
            except Exception as exc:
                self.reply(502, {"error": {"message": f"{type(exc).__name__}: {exc}"}})

        def reply(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:
            pass  # every call is in llm_calls/

    return Handler


def serve(models: dict, calls_dir: Path, port: int = 0) -> int:
    """Start the proxy on a background thread and return its port; 0 picks a free one."""
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(Proxy(models, calls_dir)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]
