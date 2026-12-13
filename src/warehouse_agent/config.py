"""Settings from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    api_key: str = field(default_factory=lambda: os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY", ""))
    base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", GROQ_BASE_URL))
    # small, fast model routes; the large model writes SQL and answers
    planner_model: str = field(default_factory=lambda: _env("PLANNER_MODEL", "openai/gpt-oss-20b"))
    model: str = field(default_factory=lambda: _env("MODEL", "openai/gpt-oss-120b"))
    reasoning_effort: str | None = field(default_factory=lambda: _env("REASONING_EFFORT", "low") or None)
    embedder: str = field(default_factory=lambda: _env("EMBEDDER", "auto"))
    vector_backend: str = field(default_factory=lambda: _env("VECTOR_BACKEND", "auto"))
    db_path: Path = field(default_factory=lambda: Path(_env("WAREHOUSE_DB", "data/warehouse.duckdb")))
    cache_path: Path = field(default_factory=lambda: Path(_env("LLM_CACHE", ".cache/llm_cache.sqlite")))
    traces_path: Path = field(default_factory=lambda: Path(_env("TRACES_DB", ".cache/traces.sqlite")))
    max_repairs: int = field(default_factory=lambda: int(_env("MAX_REPAIRS", "2")))
    k_docs: int = 4
    k_tables: int = 4
    k_examples: int = 3
    query_timeout_s: float = 10.0
    max_rows: int = 1000
    rpm: int = field(default_factory=lambda: int(_env("LLM_RPM", "28")))
    tpm: int = field(default_factory=lambda: int(_env("LLM_TPM", "7500")))
