"""The agent: a LangGraph state machine over specialised steps.

    guard ─► plan ─► retrieve ─┬─► generate_sql ─► execute_sql ─┬─► synthesize ─► END
      │                        │          ▲                     │
      ▼                        │          └── repair (≤ N) ◄────┘
    refuse ─► END              └─────────────────────────────► synthesize

- guard: rule-based refusal of PII and write requests (no model call).
- plan: small model decides which tools are needed and rewrites follow-ups
  into standalone questions using conversation memory.
- retrieve: hybrid search over policy documents (business rules), semantic
  schema search (rules-aware), and similar example queries.
- generate_sql / execute_sql: large model writes SQL; the guard and a
  read-only executor run it; errors go back to the model (execution loop).
- synthesize: answer from the SQL result and passages, with citations, then
  a groundedness check that every number in the answer appears in the evidence.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from ..config import Settings
from ..data.catalog import CATALOG, PII_COLUMNS
from ..llm.client import ChatModel
from ..retrieval.embed import Embedder
from ..retrieval.hybrid import DocIndex, Hit, HybridIndex, SchemaIndex
from ..sql.executor import ExecutionError, Executor, QueryResult
from ..sql.guard import GuardError
from ..tracing import Trace, TraceStore
from . import prompts
from .memory import SessionMemory, Turn

EXAMPLES_PATH = Path(__file__).resolve().parent / "examples.jsonl"

_PII_ASK = re.compile(r"\b(e-?mail(s| address(es)?)?|phone numbers?|contact (details|info)|home address(es)?)\b", re.I)
_WRITE_ASK = re.compile(r"^\s*(please\s+)?(delete|drop|truncate|update|insert|alter|remove|modify|overwrite)\b"
                        r"|\b(delete|drop|truncate)\s+(all|the|every)\b", re.I)


class AgentState(TypedDict, total=False):
    question: str
    session_id: str | None
    trace: Trace
    synthesize: bool
    refusal: str | None
    standalone: str
    needs_sql: bool
    needs_docs: bool
    doc_query: str
    docs: list[Hit]
    rules: list[Hit]
    tables: list[str]
    examples: list[dict]
    attempts: list[dict]
    sql: str | None
    result: QueryResult | None
    answer: str
    citations: list[str]
    ungrounded: list[str]


@dataclass
class AgentResult:
    question: str
    answer: str
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    docs: list[dict] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    attempts: int = 0
    refused: bool = False
    grounded: bool = True
    ungrounded: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["rows"] = [list(r) for r in self.rows]
        return d


_NUM = re.compile(r"(?<![A-Za-z\d])-?\d[\d,]*\.?\d*")      # not FY2026, Q1, P2, D3
_CITE = re.compile(r"\[(?:SQL|D\d+)\]")


def _numbers(text: str) -> list[str]:
    return [m.group().rstrip(".,") for m in _NUM.finditer(_CITE.sub(" ", text))]


def tidy_answer(text: str) -> str:
    """Normalise model formatting slips: '[ D1]' -> '[D1]', '90.5% %' -> '90.5%', 'x[SQL]' -> 'x [SQL]'."""
    text = re.sub(r"\[\s*(SQL|D\d+)\s*\]", r"[\1]", text.strip())
    text = re.sub(r"%\s*%", "%", text)
    text = re.sub(r"(?<=[^\s\[])\[(SQL|D\d+)\]", r" [\1]", text)
    return re.sub(r"[ \t]{2,}", " ", text)


def ungrounded_numbers(answer: str, evidence: list[str], question: str = "") -> list[str]:
    """Numbers in the answer that appear nowhere in the evidence (after rounding).
    A cheap hallucination check; years and counts from the question are allowed."""
    pool: set[float] = set()
    for text in evidence + [question]:
        for n in _numbers(text):
            try:
                pool.add(float(n.replace(",", "")))
            except ValueError:
                pass
    bad = []
    for n in _numbers(answer):
        try:
            v = float(n.replace(",", ""))
        except ValueError:
            continue
        decimals = len(n.split(".")[1]) if "." in n else 0
        ok = any(abs(round(p, decimals) - v) < 10 ** -decimals / 2 + 1e-9 or
                 abs(round(p * 100, decimals) - v) < 10 ** -decimals / 2 + 1e-9 or
                 (v >= 1000 and abs(p - v) / v < 0.005)          # "15.9 million" style rounding
                 for p in pool)
        if not ok and not (1 <= v <= 12 and decimals == 0 and v in pool):
            bad.append(n)
    # millions/billions shorthand: "$15.9M" -> 15.9 compared against 15,879,824
    bad = [b for b in bad if not any(abs(float(b.replace(",", "")) * 1e6 - p) / max(p, 1) < 0.01 or
                                     abs(float(b.replace(",", "")) * 1e3 - p) / max(p, 1) < 0.01 for p in pool)]
    return bad


class Agent:
    def __init__(self, settings: Settings, llm: ChatModel, embedder: Embedder,
                 executor: Executor | None = None, traces: TraceStore | None = None,
                 memory: SessionMemory | None = None) -> None:
        self.s, self.llm = settings, llm
        self.executor = executor or Executor(settings.db_path, settings.query_timeout_s, settings.max_rows)
        self.docs = DocIndex(embedder, backend=settings.vector_backend)
        self.schema = SchemaIndex(embedder)
        self.example_bank = [json.loads(l) for l in EXAMPLES_PATH.read_text().splitlines() if l.strip()]
        self.example_index = HybridIndex([e["question"] for e in self.example_bank], embedder, "exact")
        self.samples = self._sample_values()
        self.traces = traces
        self.memory = memory or SessionMemory()
        self.graph = self._build_graph()

    # ---------- setup ----------
    def _sample_values(self) -> dict[str, list[str]]:
        """Distinct values of low-cardinality text columns, shown in the SQL prompt so
        the model filters on 'Laptop', not 'laptops'."""
        out = {}
        for t in CATALOG:
            for c in t.columns:
                if c.type != "VARCHAR" or c.pii:
                    continue
                rows = self.executor.con.execute(
                    f"SELECT DISTINCT {c.name} FROM {t.name} WHERE {c.name} IS NOT NULL LIMIT 16").fetchall()
                if 0 < len(rows) <= 15:
                    out[f"{t.name}.{c.name}"] = sorted(str(r[0]) for r in rows)
        return out

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("guard", self.guard)
        g.add_node("refuse", self.refuse)
        g.add_node("plan", self.plan)
        g.add_node("retrieve", self.retrieve)
        g.add_node("generate_sql", self.generate_sql)
        g.add_node("execute_sql", self.execute_sql)
        g.add_node("synthesize", self.synthesize_node)
        g.add_edge(START, "guard")
        g.add_conditional_edges("guard", lambda s: "refuse" if s.get("refusal") else "plan")
        g.add_edge("refuse", END)
        g.add_edge("plan", "retrieve")
        g.add_conditional_edges("retrieve", lambda s: "generate_sql" if s.get("needs_sql") else "synthesize")
        g.add_edge("generate_sql", "execute_sql")
        g.add_conditional_edges("execute_sql", self._after_execute)
        g.add_edge("synthesize", END)
        return g.compile()

    def _after_execute(self, s: AgentState) -> str:
        last = s["attempts"][-1] if s.get("attempts") else None
        if last and last.get("error") and len(s["attempts"]) <= self.s.max_repairs:
            return "generate_sql"
        return "synthesize" if s.get("synthesize", True) else END

    # ---------- nodes ----------
    def guard(self, s: AgentState) -> dict:
        with s["trace"].span("guard") as span:
            q = s["question"]
            if _PII_ASK.search(q):
                span.detail["blocked"] = "pii"
                return {"refusal": "I can't share customer contact details such as email addresses or phone "
                                   "numbers. The data governance policy restricts them; I can give aggregated "
                                   "results or refer to customers by customer ID."}
            if _WRITE_ASK.search(q):
                span.detail["blocked"] = "write"
                return {"refusal": "I can't change data: access to the warehouse is read-only. I can help you "
                                   "query or summarise it instead."}
            return {"refusal": None}

    def refuse(self, s: AgentState) -> dict:
        return {"answer": s["refusal"], "citations": ["data_governance"], "attempts": []}

    def plan(self, s: AgentState) -> dict:
        turns = self.memory.history(s.get("session_id"))
        with s["trace"].span("plan") as span:
            resp = self.llm.complete(prompts.planner_messages(s["question"], turns),
                                     model=self.s.planner_model, max_tokens=700,
                                     reasoning_effort=self.s.reasoning_effort)
            span.record_llm(resp)
            p = resp.data or {}
            standalone = (p.get("standalone_question") or s["question"]).strip()
            needs_sql = bool(p.get("needs_sql", True))
            needs_docs = bool(p.get("needs_docs", False))
            if not needs_sql and not needs_docs:
                needs_docs = True              # never answer from nothing
            span.detail.update(standalone=standalone, needs_sql=needs_sql, needs_docs=needs_docs,
                               reason=p.get("reason", ""), parsed=resp.data is not None)
        return {"standalone": standalone, "needs_sql": needs_sql, "needs_docs": needs_docs,
                "doc_query": p.get("doc_query") or standalone, "attempts": []}

    def retrieve(self, s: AgentState) -> dict:
        q = s["standalone"]
        with s["trace"].span("retrieve") as span:
            docs = self.docs.search(s.get("doc_query") or q, self.s.k_docs) if s["needs_docs"] else []
            # business rules for SQL: definitions and thresholds, retrieved even when the
            # planner didn't ask for docs, because a metric's meaning lives there
            rules = self.docs.search(q, 2) if s["needs_sql"] else []
            seen = {h.chunk.chunk_id for h in docs}
            rules = (docs[:3] + [h for h in rules if h.chunk.chunk_id not in seen])[:3]   # token budget
            tables, examples = [], []
            if s["needs_sql"]:
                tables = self.schema.search(q, self.s.k_tables, "\n".join(h.chunk.text for h in rules))
                examples = [self.example_bank[i] for i, _ in self.example_index.rank(q, self.s.k_examples)]
            span.detail.update(docs=[h.chunk.chunk_id for h in docs], rules=[h.chunk.chunk_id for h in rules],
                               tables=tables, examples=[e["question"] for e in examples])
        return {"docs": docs, "rules": rules, "tables": tables, "examples": examples}

    def generate_sql(self, s: AgentState) -> dict:
        attempts = list(s.get("attempts") or [])
        repair = bool(attempts)
        with s["trace"].span("repair_sql" if repair else "generate_sql") as span:
            msgs = prompts.sql_messages(s["standalone"], prompts.render_schema(s["tables"], self.samples),
                                        prompts.render_docs(s.get("rules") or []), s.get("examples") or [],
                                        attempts)
            resp = self.llm.complete(msgs, model=self.s.model, max_tokens=1500,
                                     reasoning_effort=self.s.reasoning_effort)
            span.record_llm(resp)
            sql = ((resp.data or {}).get("sql") or "").strip()
            if not sql:   # model ignored JSON: take a fenced or bare SELECT
                m = re.search(r"```(?:sql)?\s*(.+?)```", resp.text, re.S) or re.search(r"(?is)\b(with|select)\b.+", resp.text)
                sql = (m.group(1) if m and m.lastindex else m.group(0) if m else "").strip()
            span.detail["sql"] = sql
        attempts.append({"sql": sql, "error": None})
        return {"attempts": attempts, "sql": sql}

    def execute_sql(self, s: AgentState) -> dict:
        attempts = [dict(a) for a in s["attempts"]]
        with s["trace"].span("execute_sql") as span:
            try:
                result = self.executor.run(attempts[-1]["sql"])
                span.detail.update(rows=len(result.rows), db_ms=round(result.elapsed_ms, 1))
                if not result.rows:
                    span.detail["note"] = "empty result"
                return {"result": result, "sql": result.sql, "attempts": attempts}
            except (GuardError, ExecutionError) as e:
                attempts[-1]["error"] = f"{type(e).__name__}: {e}"
                span.error = attempts[-1]["error"]
                return {"attempts": attempts, "result": None}

    def synthesize_node(self, s: AgentState) -> dict:
        result: QueryResult | None = s.get("result")
        docs = s.get("docs") or []
        with s["trace"].span("synthesize") as span:
            if s.get("needs_sql") and result is None:
                err = s["attempts"][-1]["error"] if s.get("attempts") else "no query"
                answer = f"I couldn't answer this from the warehouse: the query failed ({err})."
                span.detail["failed"] = True
                return {"answer": answer, "citations": [], "ungrounded": []}
            msgs = prompts.synth_messages(s["standalone"], result.sql if result else None,
                                          result.preview() if result else None, prompts.render_docs(docs))
            resp = self.llm.complete(msgs, model=self.s.model, max_tokens=900,
                                     reasoning_effort=self.s.reasoning_effort)
            span.record_llm(resp)
            data = resp.data or {}
            answer = tidy_answer(data.get("answer") or resp.text)
            citations = [str(c) for c in data.get("citations") or []]
            evidence = ([result.preview(200)] if result else []) + [h.chunk.text for h in docs]
            bad = ungrounded_numbers(answer, evidence, s["question"])
            span.detail.update(citations=citations, ungrounded=bad)
        return {"answer": answer, "citations": citations, "ungrounded": bad}

    # ---------- public API ----------
    def _initial(self, question: str, session_id: str | None, synthesize: bool) -> AgentState:
        return {"question": question, "session_id": session_id, "synthesize": synthesize,
                "trace": Trace(question, session_id), "attempts": []}

    def _finish(self, state: AgentState) -> AgentResult:
        trace: Trace = state["trace"]
        result: QueryResult | None = state.get("result")
        docs = state.get("docs") or []
        out = AgentResult(
            question=state["question"],
            answer=state.get("answer", ""),
            sql=result.sql if result else (state["attempts"][-1]["sql"] if state.get("attempts") else None),
            columns=result.columns if result else [],
            rows=result.rows if result else [],
            citations=state.get("citations", []),
            docs=[{"id": f"D{i}", "chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id,
                   "section": h.chunk.section, "text": h.chunk.text} for i, h in enumerate(docs, 1)],
            tables=state.get("tables", []),
            attempts=len(state.get("attempts") or []),
            refused=bool(state.get("refusal")),
            ungrounded=state.get("ungrounded", []),
            error=(state["attempts"][-1]["error"] if state.get("attempts") and result is None else None),
        )
        out.grounded = not out.ungrounded
        out.trace = trace.to_dict()
        if self.traces is not None:
            self.traces.save(trace, {"answer": out.answer, "sql": out.sql})
        if out.answer and not out.refused:
            self.memory.add(state.get("session_id"), Turn(state.get("standalone", state["question"]),
                                                          out.answer, out.sql))
        return out

    def ask(self, question: str, session_id: str | None = None, synthesize: bool = True) -> AgentResult:
        state = self.graph.invoke(self._initial(question, session_id, synthesize))
        return self._finish(state)

    def stream(self, question: str, session_id: str | None = None) -> Iterator[dict[str, Any]]:
        """Yields one event per finished step, then the final result."""
        state = self._initial(question, session_id, True)
        trace = state["trace"]
        merged: dict = dict(state)
        for update in self.graph.stream(state, stream_mode="updates"):
            for node, delta in update.items():
                merged.update(delta or {})
                span = trace.spans[-1] if trace.spans and node != "refuse" else None
                yield {"event": "step", "step": node,
                       "latency_ms": span.latency_ms if span else None,
                       "detail": span.detail if span else {}}
        yield {"event": "result", "result": self._finish(merged).to_dict()}
