"""SQL guardrails, applied to every query before it reaches the warehouse.

Checks are made on the parsed syntax tree (sqlglot), not on the text, so
comments, casing and quoting tricks don't get past them:
  1. exactly one statement, and it must be a SELECT (CTEs and set operations allowed)
  2. no DDL, DML, PRAGMA, SET, ATTACH, COPY, EXPORT ...
  3. only catalog tables; no file or system table functions (read_csv, glob, duckdb_*)
  4. no restricted PII columns, and no SELECT *, COLUMNS(...) or whole-row reference
     (``SELECT c FROM dim_customer c``, ``to_json(c)``) over a table that has them
  5. a row limit: LIMIT added when missing, clamped when too large
The executor adds a second layer: a read-only connection with external
file access disabled and a query timeout.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from ..data.catalog import PII_COLUMNS, TABLES

_FORBIDDEN_NAMES = ("Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge", "Command",
                    "Pragma", "Set", "Copy", "Attach", "Detach", "Use", "Transaction", "Commit",
                    "Rollback", "TruncateTable", "Grant", "Export", "LoadData", "Install")
FORBIDDEN_NODES = tuple(getattr(exp, n) for n in _FORBIDDEN_NAMES if hasattr(exp, n))
BLOCKED_FUNCTION_PREFIXES = ("read_", "glob", "parquet_", "csv_", "json_scan", "sniff_csv",
                             "duckdb_", "pragma_", "sqlite_", "postgres_", "mysql_", "httpfs", "getenv",
                             "query_table", "query")
PII_TABLES = {t.name for t in TABLES.values() if any(c.pii for c in t.columns)}


class GuardError(ValueError):
    """Raised when a query is not allowed. The message is shown to the model for repair."""


@dataclass
class GuardResult:
    sql: str
    tables: set[str] = field(default_factory=set)
    limit_added: bool = False


def _function_names(tree: exp.Expression) -> set[str]:
    names = set()
    for node in tree.find_all(exp.Func):
        if isinstance(node, exp.Anonymous):
            names.add(str(node.this).lower())
        else:
            names.add(node.sql_name().lower())
    for t in tree.find_all(exp.Table):         # table functions: FROM read_csv('x')
        if isinstance(t.this, exp.Func):
            f = t.this
            names.add(str(f.this).lower() if isinstance(f, exp.Anonymous) else f.sql_name().lower())
    return names


def check_sql(sql: str, max_rows: int = 1000) -> GuardResult:
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise GuardError("empty query")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise GuardError(f"could not parse SQL: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise GuardError("only one SQL statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
        raise GuardError(f"only SELECT queries are allowed (got {tree.key.upper()})")
    bad = next(tree.find_all(*FORBIDDEN_NODES), None) if FORBIDDEN_NODES else None
    if bad is not None:
        raise GuardError(f"{bad.key.upper()} statements are not allowed; the warehouse is read-only")

    for name in _function_names(tree):
        if name.startswith(BLOCKED_FUNCTION_PREFIXES):
            raise GuardError(f"function {name}() is not allowed")

    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = set()
    row_refs = set()   # names a PII table can be referenced by as a whole row (DuckDB: SELECT c FROM t c)
    for t in tree.find_all(exp.Table):
        if isinstance(t.this, exp.Func):
            continue
        name = t.name.lower()
        if not name or name in ctes:
            continue
        db, catalog = t.args.get("db"), t.args.get("catalog")
        if catalog is not None or (db is not None and db.name.lower() != "main"):
            raise GuardError(f"schema-qualified table {t.sql()} is not allowed")
        if name not in TABLES:
            raise GuardError(f"unknown table {name}; available tables: {', '.join(sorted(TABLES))}")
        if name in PII_TABLES:
            if db is not None:
                raise GuardError(f"refer to {name} without a schema prefix")
            row_refs |= {name, t.alias_or_name.lower()}
        tables.add(name)

    for col in tree.find_all(exp.Column):
        if col.name.lower() in PII_COLUMNS:
            raise GuardError(f"column {col.name} is restricted personal data (data governance policy)")
    for col in tree.find_all(exp.Column):
        if not col.table and col.name.lower() in row_refs:
            raise GuardError(f"whole-row reference {col.name} is not allowed on a table with restricted columns; list the columns you need")
    if tables & PII_TABLES:
        if any(isinstance(f, exp.Columns) or (isinstance(f, exp.Anonymous) and str(f.this).lower() == "columns")
               for f in tree.find_all(exp.Func)):
            raise GuardError("COLUMNS(...) is not allowed on a table with restricted columns; list the columns you need")
        for star in tree.find_all(exp.Star):
            parent = star.parent
            if isinstance(parent, exp.Count) or isinstance(star.parent, exp.Func):
                continue   # COUNT(*) is fine
            raise GuardError("SELECT * is not allowed on dim_customer (restricted columns); list the columns you need")

    limit_added = False
    if isinstance(tree, exp.Select):
        limit = tree.args.get("limit")
        if limit is None:
            tree = tree.limit(max_rows)
            limit_added = True
        else:
            try:
                value = int(limit.expression.this) if limit.expression is not None else None
            except (TypeError, ValueError):
                value = None
            if value is None or value > max_rows:
                tree = tree.limit(max_rows)
    else:
        tree = exp.select("*").from_(tree.subquery("q")).limit(max_rows)
        limit_added = True
    return GuardResult(sql=tree.sql(dialect="duckdb"), tables=tables, limit_added=limit_added)
