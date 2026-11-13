"""What a Claude call costs, per token type at API list price (ISSUES.md T10). Both methods' meters use it.

`usage` is the API's usage block, the same in Messages API responses, `claude -p` JSON output and Claude
Code transcripts:
uncached input, cache writes split by TTL in `cache_creation`, cache reads and output. A usage without
the TTL split counts all its writes as 1-hour writes, the only kind any recorded call made.

Prices are USD per million tokens. Sources and checks are in T10:
- Opus 5.5 reproduces the CLI's `total_cost_usd` exactly on 16 calls.
- Sonnet 5.5's cache read is fitted ($0.10) where the bundled list says $0.20; it reproduces the CLI's
  cost exactly on the 23 calls of runs/smoke/sh-mh-01.
- Haiku 5.5's cache read was never measured. It is set to 0.1× input; a Haiku judge run reads about
  5,000 tokens, so it moves a run's cost by less than $0.0001.
- Fable 5.2's input, cache read and output are the list prices in the Claude API skill (cached
  2026-11-03); its cache writes are 2× and 1.25× input, as for the others. Not yet checked against the CLI.
"""
from __future__ import annotations

PRICES = {
    "claude-opus-5-5": {"input": 4.00, "write_1h": 8.00, "write_5m": 5.00, "read": 0.20, "output": 20.00},
    "claude-sonnet-5-5": {"input": 2.00, "write_1h": 4.00, "write_5m": 2.50, "read": 0.10, "output": 10.00},
    "claude-haiku-5-5": {"input": 0.10, "write_1h": 0.20, "write_5m": 0.125, "read": 0.01, "output": 0.50},
    "claude-fable-5-2": {"input": 8.00, "write_1h": 16.00, "write_5m": 10.00, "read": 0.20, "output": 40.00},
}

# Shinka's novelty filter embeds with this, outside the CLI: $0.20 per million input tokens
# (ai.google.dev/gemini-api/docs/pricing, checked 2026-10-24).
EMBEDDING_PRICE = 0.20


def call_cost(model: str, usage: dict | None) -> float:
    """USD for one call. A call without usage (it failed before the model answered) cost nothing."""
    if not usage:
        return 0.0
    price = PRICES[model]
    writes = usage.get("cache_creation") or {}
    write_5m = writes.get("ephemeral_5m_input_tokens", 0)
    write_1h = writes.get("ephemeral_1h_input_tokens", usage.get("cache_creation_input_tokens", 0) - write_5m)
    return (usage.get("input_tokens", 0) * price["input"] + write_1h * price["write_1h"]
            + write_5m * price["write_5m"] + usage.get("cache_read_input_tokens", 0) * price["read"]
            + usage.get("output_tokens", 0) * price["output"]) / 1e6
