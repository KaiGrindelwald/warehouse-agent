"""OpenAI-compatible chat client (Groq by default) built for free-tier limits.

- Client-side rate limiting per model: requests and tokens per minute, so
  we wait before sending instead of collecting 429s.
- Retries on 429 and 5xx, honouring the server's retry-after.
- A daily-quota 429 raises QuotaExhausted, so the evaluation stops cleanly
  and resumes later from its cache.
- A SQLite response cache keyed by (model, messages, params): reruns and
  resumed evaluations cost no quota.
- JSON mode with a lenient parser and a fallback when the server rejects it.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The provider's daily limit is used up; retrying now will not help."""


@dataclass
class LLMResponse:
    text: str
    data: dict | None
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False


class ChatModel(Protocol):
    def complete(self, messages: list[dict], *, model: str, json_mode: bool = True,
                 temperature: float = 0.0, max_tokens: int = 1024,
                 reasoning_effort: str | None = None) -> LLMResponse: ...


def parse_json(text: str) -> dict | None:
    """Parse a JSON object from model output: plain, fenced, or embedded in prose."""
    if not text:
        return None
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [text] + ([fence.group(1)] if fence else [])
    start = text.find("{")
    if start != -1:
        depth, in_str, esc = 0, False, False
        for i, ch in enumerate(text[start:], start):
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class _Window:
    events: deque = field(default_factory=deque)   # (timestamp, tokens)


class RateLimiter:
    """Sliding 60-second window per model, for requests and tokens."""

    def __init__(self, rpm: int, tpm: int) -> None:
        self.rpm, self.tpm = rpm, tpm
        self.windows: dict[str, _Window] = {}
        self.lock = threading.Lock()

    def acquire(self, model: str, tokens: int, sleep=time.sleep, now=time.monotonic) -> float:
        waited = 0.0
        while True:
            with self.lock:
                w = self.windows.setdefault(model, _Window())
                t = now()
                while w.events and t - w.events[0][0] >= 60:
                    w.events.popleft()
                used = sum(n for _, n in w.events)
                if len(w.events) < self.rpm and (used + tokens <= self.tpm or not w.events):
                    w.events.append((t, tokens))
                    return waited
                delay = 60 - (t - w.events[0][0]) + 0.05
            sleep(delay)
            waited += delay


class ResponseCache:
    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self.lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
            self.db.commit()


_RETRY_IN = re.compile(r"try again in (?:(\d+)m)?([\d.]+)s", re.I)


def _retry_after(err: Exception) -> float | None:
    resp = getattr(err, "response", None)
    headers = getattr(resp, "headers", None) or {}
    for h in ("retry-after", "x-ratelimit-reset-tokens"):
        v = headers.get(h)
        if v:
            try:
                return float(str(v).rstrip("s"))
            except ValueError:
                pass
    m = _RETRY_IN.search(str(err))
    if m:
        return float(m.group(1) or 0) * 60 + float(m.group(2))
    return None


def _is_daily_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return any(s in msg for s in ("tokens per day", "requests per day", "(tpd)", "(rpd)"))


class LLMClient:
    def __init__(self, base_url: str, api_key: str, *, cache_path: str | Path | None = None,
                 rpm: int = 28, tpm: int = 7500, max_retries: int = 6, timeout: float = 90.0,
                 client: Any = None, sleep=time.sleep) -> None:
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
        self.client = client
        self.cache = ResponseCache(cache_path) if cache_path else None
        self.limiter = RateLimiter(rpm, tpm)
        self.max_retries = max_retries
        self.sleep = sleep
        self.calls = 0          # requests actually sent (cache hits excluded)

    @staticmethod
    def cache_key(model: str, messages: list[dict], **params) -> str:
        blob = json.dumps({"model": model, "messages": messages, **params}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, messages: list[dict], *, model: str, json_mode: bool = True,
                 temperature: float = 0.0, max_tokens: int = 1024,
                 reasoning_effort: str | None = None) -> LLMResponse:
        params = {"json_mode": json_mode, "temperature": temperature, "max_tokens": max_tokens,
                  "reasoning_effort": reasoning_effort}
        key = self.cache_key(model, messages, **params)
        if self.cache and (hit := self.cache.get(key)):
            return LLMResponse(hit["text"], parse_json(hit["text"]) if json_mode else None, model,
                               hit["prompt_tokens"], hit["completion_tokens"], 0.0, cached=True)

        kwargs: dict[str, Any] = {"model": model, "messages": messages,
                                  "temperature": temperature, "max_tokens": max_tokens}
        extra: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if reasoning_effort:
            extra["reasoning_effort"] = reasoning_effort
        est = sum(estimate_tokens(m["content"]) for m in messages) + min(max_tokens, 600)

        attempt = 0
        while True:
            self.limiter.acquire(model, est, sleep=self.sleep)
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs, extra_body=extra or None)
                break
            except Exception as e:   # openai.* errors; matched by attributes so tests can fake them
                status = getattr(e, "status_code", None)
                msg = str(e).lower()
                if status == 400 and json_mode and ("json" in msg or "response_format" in msg):
                    if "response_format" in kwargs:              # model produced invalid JSON or the
                        kwargs.pop("response_format")            # endpoint lacks JSON mode: retry once
                        continue                                 # without it and parse leniently
                    raise LLMError(str(e)) from e
                if status == 400 and "reasoning" in msg and extra:
                    extra.pop("reasoning_effort", None)
                    continue
                if status == 429 and _is_daily_limit(e):
                    raise QuotaExhausted(str(e)) from e
                if status in (429, 500, 502, 503, 504) or status is None and "timeout" in msg:
                    attempt += 1
                    if attempt > self.max_retries:
                        raise LLMError(f"giving up after {attempt} attempts: {e}") from e
                    self.sleep(_retry_after(e) or min(2 ** attempt, 30))
                    continue
                raise LLMError(str(e)) from e
        latency = (time.perf_counter() - t0) * 1000
        self.calls += 1
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        pt = int(getattr(usage, "prompt_tokens", 0) or 0)
        ct = int(getattr(usage, "completion_tokens", 0) or 0)
        if self.cache and text:
            self.cache.put(key, {"text": text, "prompt_tokens": pt, "completion_tokens": ct})
        return LLMResponse(text, parse_json(text) if json_mode else None, model, pt, ct, latency)
