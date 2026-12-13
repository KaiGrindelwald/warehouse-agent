"""Prompts for each agent step. The first line names the step (used by the
test double and visible in traces). Every step answers in JSON."""
from __future__ import annotations

import json

from ..data.catalog import TABLES

PLANNER = """ROLE: planner
You are the planner of an analytics assistant for Lumen, a consumer electronics retailer. You decide which tools a question needs.

Tools:
- sql: queries the sales data warehouse (orders, sales, products, stores, customers, returns, deliveries, support tickets).
- docs: searches company policy documents (metric definitions, return policy, delivery SLAs and targets, discount rules, fiscal calendar, CarePlus plans, loyalty tiers, regional organization, support targets, data governance).

Rules:
- needs_sql = true when the answer needs numbers or lists from the warehouse.
- needs_docs = true when the question asks about a policy, or uses a business term, target, threshold, cap, window, SLA or definition (for example net revenue, attach rate, return rate, gross margin, CSAT, on time, violated, outside the window, met the target). Both can be true.
- If the question is a follow-up, rewrite it as a standalone question using the conversation.
- doc_query: a short search query for the documents, or "" if docs are not needed.

Return JSON: {"standalone_question": "...", "needs_sql": true|false, "needs_docs": true|false, "doc_query": "...", "reason": "one short sentence"}"""

SQL = """ROLE: sql
You write one DuckDB SQL query that answers a business question over Lumen's retail data warehouse.

Rules:
- Use only the tables and columns listed below. Never select email or phone.
- Report time periods through dim_date (JOIN dim_date d ON d.date = <date column>). Fiscal years start on 1 October; FY2026 = Oct 2025 to Sep 2026.
- When a business rule below defines a metric, threshold, target, cap or window, follow it exactly.
- fact_sales has one row per order line: count orders with COUNT(DISTINCT order_id).
- Online deliveries: fact_shipments has one row per online order; the order's region is the region of its store.
- Percentages: multiply by 100 and round to 2 decimals. Money: round to 2 decimals.
- Return only the columns needed, with clear aliases. For "which ..." questions return the name and the metric; for top N use ORDER BY ... LIMIT N.
- Match text values exactly as listed (e.g. category = 'Laptop').

Return JSON: {"sql": "...", "assumptions": "one short sentence"}"""

SYNTH = """ROLE: synthesize
You answer a business question for an executive, using only the evidence given: the SQL result and the numbered document passages.

Rules:
- 1 to 4 sentences. Lead with the answer. Give numbers with units (USD, %, days) exactly as they appear in the evidence.
- If a policy target or limit applies, say whether it was met.
- If the evidence does not answer the question, say what is missing. Never invent numbers.
- Cite sources inline: [SQL] for the query result, [D1], [D2] ... for passages.

Return JSON: {"answer": "...", "citations": ["SQL", "D1"]}"""

BASELINE = """ROLE: baseline
You write one DuckDB SQL query that answers a business question over a retail data warehouse. Use only the tables and columns below. Percentages: multiply by 100 and round to 2 decimals; money: round to 2 decimals.

Return JSON: {"sql": "..."}"""


def render_schema(table_names: list[str], samples: dict[str, list[str]]) -> str:
    out = []
    for name in table_names:
        t = TABLES[name]
        out.append(f"TABLE {t.name} -- {t.description}")
        for c in t.columns:
            if c.pii:
                continue
            line = f"  {c.name} {c.type} -- {c.description}"
            vals = samples.get(f"{t.name}.{c.name}")
            if vals:
                line += f" [values: {', '.join(vals)}]"
            out.append(line)
        if t.joins:
            out.append("  joins: " + "; ".join(t.joins))
    return "\n".join(out)


def render_docs(hits) -> str:
    return "\n\n".join(f"[D{i}] ({h.chunk.doc_id} > {h.chunk.section or 'intro'})\n{h.chunk.text}"
                       for i, h in enumerate(hits, start=1))


def render_history(turns) -> str:
    if not turns:
        return "(no earlier turns)"
    return "\n".join(f"User: {t.question}\nAssistant: {t.answer[:300]}" for t in turns)


def planner_messages(question: str, turns) -> list[dict]:
    return [{"role": "system", "content": PLANNER},
            {"role": "user", "content": f"Conversation so far:\n{render_history(turns)}\n\nQuestion: {question}"}]


def sql_messages(question: str, schema: str, rules: str, examples: list[dict],
                 attempts: list[dict]) -> list[dict]:
    ex = "\n\n".join(f"Q: {e['question']}\nSQL: {e['sql']}" for e in examples) or "(none)"
    user = (f"Schema:\n{schema}\n\nBusiness rules:\n{rules or '(none retrieved)'}\n\n"
            f"Examples of good queries:\n{ex}\n\nQuestion: {question}")
    msgs = [{"role": "system", "content": SQL}, {"role": "user", "content": user}]
    for a in attempts:
        msgs.append({"role": "assistant", "content": json.dumps({"sql": a["sql"]})})
        msgs.append({"role": "user", "content": f"That query failed: {a['error']}\nFix it and return JSON with the corrected sql."})
    return msgs


def synth_messages(question: str, sql: str | None, result_preview: str | None, docs: str) -> list[dict]:
    parts = [f"Question: {question}"]
    if sql:
        parts.append(f"SQL:\n{sql}\n\nSQL result:\n{result_preview or '(no rows)'}")
    parts.append(f"Document passages:\n{docs or '(none)'}")
    return [{"role": "system", "content": SYNTH}, {"role": "user", "content": "\n\n".join(parts)}]


def baseline_messages(question: str, schema: str) -> list[dict]:
    return [{"role": "system", "content": BASELINE},
            {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"}]
