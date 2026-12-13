"""Step-level tracing: every agent step records latency, tokens and details,
and traces are stored in SQLite so the API and UI can show them later."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Span:
    name: str
    start: float
    latency_ms: float = 0.0
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    error: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def record_llm(self, resp) -> None:
        self.model = resp.model
        self.prompt_tokens += resp.prompt_tokens
        self.completion_tokens += resp.completion_tokens
        self.cached = self.cached or resp.cached


@dataclass
class Trace:
    question: str
    session_id: str | None = None
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)
    spans: list[Span] = field(default_factory=list)

    @contextmanager
    def span(self, name: str, **detail):
        s = Span(name, time.perf_counter(), detail=dict(detail))
        self.spans.append(s)
        try:
            yield s
        except Exception as e:
            s.error = f"{type(e).__name__}: {e}"
            raise
        finally:
            s.latency_ms = round((time.perf_counter() - s.start) * 1000, 2)

    @property
    def total_ms(self) -> float:
        return round(sum(s.latency_ms for s in self.spans), 2)

    @property
    def tokens(self) -> dict[str, int]:
        return {"prompt": sum(s.prompt_tokens for s in self.spans),
                "completion": sum(s.completion_tokens for s in self.spans)}

    def to_dict(self) -> dict:
        d = asdict(self)
        for s in d["spans"]:
            s.pop("start", None)
        d["total_ms"], d["tokens"] = self.total_ms, self.tokens
        return d


class TraceStore:
    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS traces (trace_id TEXT PRIMARY KEY, created_at REAL, "
                        "session_id TEXT, question TEXT, body TEXT)")
        self.lock = threading.Lock()

    def save(self, trace: Trace, extra: dict | None = None) -> None:
        body = trace.to_dict() | (extra or {})
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO traces VALUES (?, ?, ?, ?, ?)",
                            (trace.trace_id, trace.created_at, trace.session_id, trace.question,
                             json.dumps(body, default=str)))
            self.db.commit()

    def get(self, trace_id: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT body FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def recent(self, n: int = 20) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT trace_id, created_at, question FROM traces "
                                   "ORDER BY created_at DESC LIMIT ?", (n,)).fetchall()
        return [{"trace_id": a, "created_at": b, "question": c} for a, b, c in rows]
