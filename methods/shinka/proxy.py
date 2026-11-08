"""A local chat-completions endpoint that answers ShinkaEvolve's model calls through Claude.

Shinka reaches a model as `local/<model>@http://127.0.0.1:<port>/v1`, and sends it only the model,
messages, temperature, max_tokens and n. It has no way to set a reasoning effort or caching. So every
call goes through here. Each model's `route` in methods/shinka/config.yaml says how it is answered:
`api` (the default) through the Messages API with the API key (ANTHROPIC_API_KEY), `cli` through
`claude -p` with the Claude login. What follows the API route's rules is its own; the rules that hold
for both routes (llm_calls/, the Meter) follow the CLI route's.

The API route:

- Each model's settings come from `models:` in methods/shinka/config.yaml: effort, max_tokens (thinking
  and answer together), timeout and cache. Thinking is adaptive, the only mode Sonnet 5.5 and Haiku 5.5
  have; effort sets how much. Shinka's temperature and max_tokens are ignored. Sonnet 5.5 and Haiku 5.5
  reject any temperature but the default 1.0, and API version 2026-10-21, which the SDK sends, rejects
  the parameter on every model; the CLI ignored it too. Shinka's limit would cut off the thinking.
- `cache: 5m` marks Shinka's system message for the 5-minute cache, so a call with the same system
  message within 5 minutes reads it instead of paying full input; `none` caches nothing. The prompt
  after it differs on every call, so nothing else is worth caching. Shinka's own Anthropic provider
  caches nothing; openevolve-bedrock puts the same one cache point after the system message.
- Calls stream, since a long answer would otherwise run into the SDK's request timeout. `timeout` is
  how long a call may wait for its next bytes.
- A call is answered only if it ended by itself (stop_reason end_turn). One that hit max_tokens has a
  cut-off answer, and a refusal has none; both are paid for, recorded, and returned as errors, and
  Shinka retries them. No fallback model is set, so every call is answered by the model it names.
- Every call that reached the model, failed ones too, is written to llm_calls/ as one JSON file:
  prompts, answer, summarized thinking, the usage the API reports (uncached input, cache writes by TTL,
  cache reads, output with thinking), its list-price cost, stop reason, request id and duration. Cost
  is computed from these files, never from Shinka's database.
- The Meter adds up what the run has spent: every call at T10's prices (methods/cost.py) and every
  embedding. Shinka stops starting proposals once it reaches the budget (run.py). Each answer also
  tells Shinka its exact cost, so Shinka's WebUI shows the same figures.
- Rate limits (429), overload (529), server errors and dropped connections are retried here, waiting
  as the API's retry-after says or backing off up to a minute. Those tries cost nothing, and failing
  would use up one of Shinka's generations. After RETRY_SECONDS, which stays under Shinka's 20-minute
  timeout, the call returns an error and Shinka retries it. Any other error (a bad request, a timeout)
  is not retried here.
- Stopping the run's process closes its connections, and the API stops generating.

The CLI route:
- The call runs `claude -p` with the Claude login, as a plain model: no tools, MCP servers, slash
  commands or settings, from a new empty temp dir, and with Shinka's system message in place of
  Claude Code's. The model sees only the prompt, as through the API.
- Each model's effort (`--effort`), timeout and cache come from `models:`. `cache: none` sets
  DISABLE_PROMPT_CACHING=1, so the CLI caches nothing and every input token is uncached; any other
  value leaves the CLI's own caching on. The CLI takes no temperature or output limit, so Shinka's
  are ignored, and it reports no thinking: `reasoning` stays empty.
- The CLI's own `total_cost_usd` and `modelUsage` are recorded with each call, a check on its cost.
- A call that gives no answer returns an error, and Shinka retries it.
- At the usage limit a call waits instead, trying again every minute until the limit resets, for up
  to LIMIT_WAIT_SECONDS, under Shinka's 20-minute timeout. Then it returns an error and Shinka retries.
- Stopping the run calls stop_calls(): a CLI left running would go on using the login, unrecorded.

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

import anthropic

from methods.cost import call_cost

RETRY_SECONDS = 18 * 60
BACKOFF_SECONDS = (5, 10, 20, 40, 60)  # then 60 s until RETRY_SECONDS
# Errors worth waiting out. An error event in the middle of a stream comes with HTTP 200, so its type counts too.
RETRYABLE_TYPES = {"rate_limit_error", "overloaded_error", "api_error"}
CACHE_TTLS = {"none": None, "5m": "5m"}

LIMIT = re.compile(r"usage limit|limit reached|hit your limit|rate limit|resets", re.IGNORECASE)
LIMIT_WAIT_SECONDS = 18 * 60
LIMIT_RETRY_SECONDS = 60
CLI_FIELDS = ("exit_code", "subtype", "is_error", "num_turns", "total_cost_usd", "modelUsage",
              "permission_denials", "api_error_status")
RUNNING: set[subprocess.Popen] = set()  # the CLI processes in flight, which stop_calls() ends


# --- the API route ----------------------------------------------------------------

class CallFailed(Exception):
    """The model was reached but gave no usable answer. `message` is what it returned, if anything."""

    def __init__(self, reason: str, message: anthropic.types.Message | None = None, error: dict | None = None):
        super().__init__(reason)
        self.message = message
        self.error = error or {}


def request(model: str, settings: dict, system: str, prompt: str) -> dict:
    """The Messages API request of one call."""
    ttl = CACHE_TTLS[settings.get("cache", "none")]
    body = {"model": model, "max_tokens": settings["max_tokens"],
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": settings["effort"]},
            "messages": [{"role": "user", "content": prompt}]}
    if system:
        block = {"type": "text", "text": system}
        if ttl:
            block["cache_control"] = {"type": "ephemeral", "ttl": ttl}
        body["system"] = [block]
    return body


def call_model(client: anthropic.Anthropic, body: dict, timeout: float) -> anthropic.types.Message:
    """One try. Raises the SDK's error if the call failed, CallFailed if it didn't end by itself."""
    with client.with_options(timeout=timeout, max_retries=0).messages.stream(**body) as stream:
        message = stream.get_final_message()
    if message.stop_reason != "end_turn":
        raise CallFailed(f"stop_reason {message.stop_reason}", message)
    return message


def wait_seconds(error: Exception, attempt: int) -> float:
    retry_after = getattr(getattr(error, "response", None), "headers", {}).get("retry-after")
    try:
        return min(float(retry_after), 60.0)
    except (TypeError, ValueError):
        return BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]


def call_model_retrying(client: anthropic.Anthropic, body: dict, timeout: float) -> anthropic.types.Message:
    """call_model, tried again while the API is rate-limited, overloaded or unreachable."""
    give_up_at = time.time() + RETRY_SECONDS
    attempt = 0
    while True:
        try:
            return call_model(client, body, timeout)
        except anthropic.APITimeoutError as error:
            raise CallFailed(f"timed out after {timeout} s", error={"type": "APITimeoutError"}) from error
        except (anthropic.APIConnectionError, anthropic.APIStatusError) as error:
            if not retryable(error):
                raise CallFailed(str(error), error=describe(error)) from error
            pause = wait_seconds(error, attempt)
            if time.time() + pause > give_up_at:
                raise CallFailed(f"still failing after {RETRY_SECONDS} s: {error}", error=describe(error)) from error
            print(f"{body['model']} waits {pause:.0f} s: {type(error).__name__}: {str(error)[:200]}", flush=True)
            time.sleep(pause)
            attempt += 1


def retryable(error: Exception) -> bool:
    if isinstance(error, anthropic.APIConnectionError):
        return True
    status = getattr(error, "status_code", 0)
    body = getattr(error, "body", None)
    kind = (body.get("error") or {}).get("type") if isinstance(body, dict) else None
    return status == 429 or status >= 500 or kind in RETRYABLE_TYPES


def describe(error: Exception) -> dict:
    response = getattr(error, "response", None)
    return {"type": type(error).__name__, "status": getattr(error, "status_code", None),
            "request_id": response.headers.get("request-id") if response is not None else None,
            "message": str(error)[-2000:]}


# --- the CLI route ----------------------------------------------------------------

def cli_environment(cache: str) -> dict:
    """The environment of a CLI call: no API key, which would bill per token instead of the login, none
    of the variables of a Claude Code session this run may have been started from, and with `cache:
    none` the CLI's switch that turns prompt caching off."""
    environment = {name: value for name, value in os.environ.items()
                   if name != "ANTHROPIC_API_KEY" and not name.startswith("DISABLE_PROMPT_CACHING")
                   and (not name.startswith("CLAUDE") or name == "CLAUDE_CODE_OAUTH_TOKEN")}
    if cache == "none":
        environment["DISABLE_PROMPT_CACHING"] = "1"
    return environment


def cli_command(model: str, effort: str, system: str) -> list[str]:
    return ["claude", "-p", "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
            "--setting-sources", "", "--output-format", "json", "--no-session-persistence",
            "--model", model, "--effort", effort, "--system-prompt", system]


def call_claude(model: str, effort: str, cache: str, system: str, prompt: str, timeout: float) -> dict:
    """Run the CLI once. Returns its parsed JSON output; is_error is set if it gave no usable output."""
    with tempfile.TemporaryDirectory(prefix="shinka-claude-") as work:
        process = subprocess.Popen(cli_command(model, effort, system), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, cwd=work, env=cli_environment(cache))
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
    """End the CLI calls in flight."""
    for process in list(RUNNING):
        process.kill()


def at_limit(result: dict) -> bool:
    return bool(result.get("is_error")) and (result.get("api_error_status") == 429
                                             or bool(LIMIT.search(str(result.get("result")))))


def call_claude_waiting_at_limit(model: str, effort: str, cache: str, system: str, prompt: str,
                                 timeout: float) -> dict:
    """call_claude, holding the call while the account is at its usage limit. Those tries cost nothing."""
    give_up_at = time.time() + LIMIT_WAIT_SECONDS
    result = call_claude(model, effort, cache, system, prompt, timeout)
    if at_limit(result):
        print(f"usage limit, {model} waits: {str(result.get('result'))[:200]}", flush=True)
    while at_limit(result) and time.time() < give_up_at:
        time.sleep(LIMIT_RETRY_SECONDS)
        result = call_claude(model, effort, cache, system, prompt, timeout)
    return result


# --- both routes ------------------------------------------------------------------

class Meter:
    """What a run has spent, in USD: its calls in llm_calls/ and its embeddings in embeddings.jsonl.
    It starts from those files, so a resumed run keeps its total. Thread-safe."""

    def __init__(self, run: Path):
        self.calls_dir = run / "llm_calls"
        self.embeddings = run / "embeddings.jsonl"
        self.lock = threading.Lock()
        self.total = spent(run)["total_usd"]

    def add_call(self, usd: float) -> None:
        with self.lock:
            self.total += usd

    def add_embedding(self, usd: float) -> None:
        with self.lock:
            self.total += usd
            with self.embeddings.open("a") as log:
                log.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "usd": usd}) + "\n")


def spent(run: Path) -> dict:
    """A run's spending from its files, priced afresh: the meter's start, and the manifest's record."""
    calls = sum(call_cost(record["model"], record["usage"])
                for record in (json.loads(path.read_text()) for path in (run / "llm_calls").glob("*.json")))
    path = run / "embeddings.jsonl"
    embeddings = sum(json.loads(line)["usd"] for line in path.read_text().splitlines()) if path.exists() else 0.0
    return {"total_usd": calls + embeddings, "calls_usd": calls, "embeddings_usd": embeddings}


def text_of(message: anthropic.types.Message | None, kind: str) -> str:
    if message is None:
        return ""
    return "".join(getattr(block, kind) for block in message.content if block.type == kind)


class Proxy:
    def __init__(self, models: dict, calls_dir: Path, meter: Meter | None = None):
        self.models = models
        self.calls_dir = calls_dir
        self.calls_dir.mkdir(parents=True, exist_ok=True)
        self.meter = meter
        # Only the API route needs the key.
        self.client = anthropic.Anthropic() if any(route(s) == "api" for s in models.values()) else None

    def complete(self, body: dict) -> dict:
        """One call, in chat-completions format. Raises if the model gave no answer."""
        model, messages = body["model"], body["messages"]
        settings = self.models[model]
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        prompt = "\n\n".join(m["content"] for m in messages if m["role"] != "system")

        start = time.time()
        answer = self.through_cli if route(settings) == "cli" else self.through_api
        content, reasoning, usage, extra = answer(model, settings, system, prompt)
        duration = round(time.time() - start, 2)
        if not content.strip():
            extra.setdefault("error_text", "an empty answer")
        cost = call_cost(model, usage)
        self.write_call(route(settings), model, settings["effort"], system, prompt, content, reasoning, usage,
                        extra, duration, cost)
        if self.meter:
            self.meter.add_call(cost)
        if not content.strip():
            raise RuntimeError(f"{model} gave no answer: {extra['error_text'][:500]}")

        usage = usage or {}
        input_tokens = sum(usage.get(name) or 0 for name in ("input_tokens", "cache_read_input_tokens",
                                                             "cache_creation_input_tokens"))
        output_tokens = usage.get("output_tokens") or 0
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens, "cost_usd": cost},
        }

    def through_api(self, model: str, settings: dict, system: str, prompt: str) -> tuple[str, str, dict | None, dict]:
        """The answer (empty if none), thinking, usage and what else to record."""
        failure = None
        try:
            message = call_model_retrying(self.client, request(model, settings, system, prompt), settings["timeout"])
        except CallFailed as error:
            failure, message = error, error.message
        usage = message.usage.model_dump(mode="json") if message is not None else None
        extra = {"stop_reason": message.stop_reason if message else None,
                 "stop_details": message.stop_details.model_dump(mode="json")
                 if message is not None and getattr(message, "stop_details", None) else None,
                 "message_id": message.id if message else None,
                 "request_id": getattr(message, "_request_id", None) if message else None,
                 "served_by": message.model if message else None,
                 "cache": settings.get("cache", "none"), "max_tokens": settings["max_tokens"]}
        content = text_of(message, "text")
        if failure:
            extra.update(error_text=str(failure)[-2000:], error=failure.error, partial_response=content)
            content = ""
        return content, text_of(message, "thinking"), usage, extra

    def through_cli(self, model: str, settings: dict, system: str, prompt: str) -> tuple[str, str, dict | None, dict]:
        """As through_api. The CLI reports no thinking."""
        cache = settings.get("cache", "none")
        result = call_claude_waiting_at_limit(model, settings["effort"], cache, system, prompt, settings["timeout"])
        content = "" if result.get("is_error") else str(result.get("result") or "")
        extra = {name: result.get(name) for name in CLI_FIELDS} | {"cache": cache}
        if not content.strip():
            extra["error_text"] = str(result.get("result"))[-2000:]
        return content, "", result.get("usage") or None, extra

    def write_call(self, backend: str, model: str, effort: str, system: str, prompt: str, response: str,
                   reasoning: str, usage: dict | None, extra: dict, duration: float, cost: float) -> None:
        now = datetime.now(timezone.utc)
        call_id = uuid.uuid4().hex
        record = {"id": call_id, "timestamp": now.isoformat(), "backend": backend, "model": model,
                  "reasoning_effort": effort, "duration_s": duration, "system_message": system,
                  "user_message": prompt, "reasoning": reasoning, "response": response, "usage": usage,
                  "cost_usd": cost, "extra": extra}
        path = self.calls_dir / f"{now.strftime('%Y%m%dT%H%M%S%f')}_{call_id}.json"
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.rename(path)


def route(settings: dict) -> str:
    """How a model is answered: `api` unless its settings say `cli`."""
    return settings.get("route", "api")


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


def serve(models: dict, calls_dir: Path, port: int = 0, meter: Meter | None = None) -> int:
    """Start the proxy on a background thread and return its port; 0 picks a free one."""
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(Proxy(models, calls_dir, meter)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]
