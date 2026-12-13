"""Scoring rules for the evaluation.

SQL and hybrid questions use execution accuracy: run the gold and predicted
queries and compare results, not SQL text. To be strict on logic and lenient on
presentation:
  - row counts must match;
  - every gold column (or the columns listed in `compare`) must match some
    predicted column, value by value; extra predicted columns are allowed;
  - numbers match within 0.1% relative or 0.01 absolute, and a fraction
    matches its percentage (0.2523 vs 25.23);
  - row order matters only when the question asks for an ordering (`ordered`).
Document questions pass if the answer contains every required fact.
"""
from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal


def _norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float, Decimal)):
        return float(v)
    if isinstance(v, (date, datetime)):
        return v.isoformat()[:10]
    return str(v).strip().lower()


def _eq(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=1e-3, abs_tol=0.01)
    return a == b


def _vec_eq(g: list, p: list, ordered: bool) -> bool:
    if len(g) != len(p):
        return False
    if ordered:
        return all(_eq(a, b) for a, b in zip(g, p))
    key = lambda v: (v is None, str(type(v)), round(v, 2) if isinstance(v, float) else v)
    try:
        return all(_eq(a, b) for a, b in zip(sorted(g, key=key), sorted(p, key=key)))
    except TypeError:
        return False


def _column_matches(gold: list, pred: list, ordered: bool) -> bool:
    if _vec_eq(gold, pred, ordered):
        return True
    if gold and all(isinstance(v, float) for v in gold + pred if v is not None):
        scaled = [v * 100 if isinstance(v, float) else v for v in pred]      # fraction vs percent
        return _vec_eq(gold, scaled, ordered)
    return False


def results_match(gold_cols: list[str], gold_rows: list[tuple], pred_cols: list[str], pred_rows: list[tuple],
                  ordered: bool = False, compare: list[str] | None = None) -> bool:
    if len(gold_rows) != len(pred_rows):
        return False
    if not gold_rows:
        return True
    g = [[_norm(v) for v in col] for col in zip(*gold_rows)]
    p = [[_norm(v) for v in col] for col in zip(*pred_rows)] if pred_rows else []
    wanted = [gold_cols.index(c) for c in compare] if compare else range(len(gold_cols))
    return all(any(_column_matches(g[i], pc, ordered) for pc in p) for i in wanted)


def answer_contains(answer: str, must_include: list[str]) -> bool:
    """Each item must appear (case-insensitive); 'a|b' means a or b."""
    text = answer.lower()
    return all(any(alt.strip().lower() in text for alt in item.split("|")) for item in must_include)
