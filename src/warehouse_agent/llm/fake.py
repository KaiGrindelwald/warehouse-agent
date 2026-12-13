"""A scripted stand-in for the LLM, so the agent graph can be tested offline.

The handler receives (role, messages, model) and returns a dict (sent as
JSON) or a string. `role` is the agent step that made the call, read from the
first line of the system prompt ("ROLE: planner", "ROLE: sql", ...).
"""
from __future__ import annotations

import json
from typing import Callable

from .client import LLMResponse, estimate_tokens, parse_json

Handler = Callable[[str, list[dict], str], dict | str]


def role_of(messages: list[dict]) -> str:
    first = messages[0]["content"].splitlines()[0] if messages else ""
    return first.removeprefix("ROLE:").strip().lower() if first.startswith("ROLE:") else "unknown"


class FakeLLM:
    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.calls: list[tuple[str, str, list[dict]]] = []   # (role, model, messages)

    def complete(self, messages: list[dict], *, model: str, json_mode: bool = True,
                 temperature: float = 0.0, max_tokens: int = 1024,
                 reasoning_effort: str | None = None) -> LLMResponse:
        role = role_of(messages)
        self.calls.append((role, model, messages))
        out = self.handler(role, messages, model)
        text = out if isinstance(out, str) else json.dumps(out)
        pt = sum(estimate_tokens(m["content"]) for m in messages)
        return LLMResponse(text, parse_json(text) if json_mode else None, model, pt,
                           estimate_tokens(text), latency_ms=1.0)

    def roles(self) -> list[str]:
        return [r for r, _, _ in self.calls]
