"""Single-shot text-to-SQL baseline: the full schema (with descriptions) in one
prompt, one model call, no documents, no examples, no repair. The agent is
compared against this in the evaluation."""
from __future__ import annotations

from dataclasses import dataclass

from ..data.catalog import CATALOG
from ..llm.client import ChatModel
from ..sql.executor import ExecutionError, Executor, QueryResult
from ..sql.guard import GuardError
from . import prompts


@dataclass
class BaselineResult:
    sql: str
    result: QueryResult | None
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class Baseline:
    def __init__(self, llm: ChatModel, executor: Executor, model: str, samples: dict[str, list[str]],
                 reasoning_effort: str | None = "low") -> None:
        self.llm, self.executor, self.model = llm, executor, model
        self.schema = prompts.render_schema([t.name for t in CATALOG], samples)
        self.reasoning_effort = reasoning_effort

    def run(self, question: str) -> BaselineResult:
        resp = self.llm.complete(prompts.baseline_messages(question, self.schema), model=self.model,
                                 max_tokens=1500, reasoning_effort=self.reasoning_effort)
        sql = ((resp.data or {}).get("sql") or "").strip()
        try:
            result, err = self.executor.run(sql), None
        except (GuardError, ExecutionError) as e:
            result, err = None, f"{type(e).__name__}: {e}"
        return BaselineResult(sql, result, err, resp.prompt_tokens, resp.completion_tokens, resp.latency_ms)
