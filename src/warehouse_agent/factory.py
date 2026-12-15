"""Wire the agent together from settings."""
from __future__ import annotations

from .agent.graph import Agent
from .agent.memory import SessionMemory
from .config import Settings
from .llm.client import ChatModel, LLMClient
from .retrieval.embed import Embedder, get_embedder
from .sql.executor import Executor
from .tracing import TraceStore


def build_llm(settings: Settings) -> LLMClient:
    if not settings.api_key:
        raise RuntimeError("Set GROQ_API_KEY (or LLM_API_KEY) to call the model.")
    return LLMClient(settings.base_url, settings.api_key, cache_path=settings.cache_path,
                     rpm=settings.rpm, tpm=settings.tpm)


def build_agent(settings: Settings | None = None, llm: ChatModel | None = None,
                embedder: Embedder | None = None) -> Agent:
    settings = settings or Settings()
    if not settings.db_path.exists():          # first start of a fresh deployment
        from .data.generate import generate
        generate(settings.db_path)
    return Agent(settings, llm or build_llm(settings), embedder or get_embedder(settings.embedder),
                 Executor(settings.db_path, settings.query_timeout_s, settings.max_rows),
                 TraceStore(settings.traces_path), SessionMemory())
