"""Short-term conversation memory per session, used to resolve follow-ups
("and for EMEA?") into standalone questions."""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass


@dataclass
class Turn:
    question: str
    answer: str
    sql: str | None = None


class SessionMemory:
    def __init__(self, max_turns: int = 5, max_sessions: int = 1000) -> None:
        self.max_turns, self.max_sessions = max_turns, max_sessions
        self._sessions: dict[str, deque[Turn]] = {}
        self._lock = threading.Lock()

    def history(self, session_id: str | None) -> list[Turn]:
        if not session_id:
            return []
        with self._lock:
            return list(self._sessions.get(session_id, ()))

    def add(self, session_id: str | None, turn: Turn) -> None:
        if not session_id:
            return
        with self._lock:
            if session_id not in self._sessions and len(self._sessions) >= self.max_sessions:
                self._sessions.pop(next(iter(self._sessions)))      # evict the oldest session
            self._sessions.setdefault(session_id, deque(maxlen=self.max_turns)).append(turn)
