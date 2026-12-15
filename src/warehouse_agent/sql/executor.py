"""Read-only DuckDB execution with a timeout and a row cap."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb

from ..data.catalog import TABLES
from .guard import GuardResult, check_sql


class ExecutionError(RuntimeError):
    pass


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple]
    elapsed_ms: float
    truncated: bool

    def preview(self, n: int = 20) -> str:
        """Compact CSV-like text of the first n rows, for prompts and logs."""
        def fmt(v):
            if isinstance(v, float):
                return f"{v:.4f}".rstrip("0").rstrip(".")
            return "NULL" if v is None else str(v)
        lines = [",".join(self.columns)] + [",".join(fmt(v) for v in r) for r in self.rows[:n]]
        if len(self.rows) > n:
            lines.append(f"... {len(self.rows) - n} more rows")
        return "\n".join(lines)


class Executor:
    def __init__(self, db_path: str | Path, timeout_s: float = 10.0, max_rows: int = 1000) -> None:
        if not Path(db_path).exists():
            raise FileNotFoundError(f"{db_path} not found; run: python -m warehouse_agent.data.generate")
        # Defence in depth behind the SQL guard: read-only, no filesystem or network access.
        self.con = duckdb.connect(str(db_path), read_only=True,
                                  config={"enable_external_access": False})
        # enable_external_access can't be switched back on while the database is open,
        # and the guard rejects SET/PRAGMA, so queries can't undo either protection.
        # (lock_configuration would be stronger, but DuckDB shares one instance per file
        # within a process, so locking it breaks every later connection.)
        self._hide_restricted_columns()
        self.timeout_s, self.max_rows = timeout_s, max_rows

    def _hide_restricted_columns(self) -> None:
        """Shadow every table that has PII columns with a temp view that leaves them out.

        Unqualified names resolve to the temp schema first, so even a query that
        slipped past the guard (a DuckDB-specific way to read a whole row, say)
        cannot see email or phone: the columns are not in the relation it reads.
        """
        catalog = self.con.execute("SELECT current_database()").fetchone()[0]
        for t in TABLES.values():
            hidden = [c.name for c in t.columns if c.pii]
            if hidden:
                cols = ", ".join(f'"{c}"' for c in hidden)
                self.con.execute(f'CREATE TEMP VIEW "{t.name}" AS '
                                 f'SELECT * EXCLUDE ({cols}) FROM "{catalog}".main."{t.name}"')

    def run(self, sql: str) -> QueryResult:
        guarded: GuardResult = check_sql(sql, self.max_rows)
        cur = self.con.cursor()          # a cursor per query: safe across threads
        timer = threading.Timer(self.timeout_s, cur.interrupt)
        t0 = time.perf_counter()
        timer.start()
        try:
            rel = cur.execute(guarded.sql)
            columns = [d[0] for d in rel.description]
            rows = rel.fetchmany(self.max_rows + 1)
        except duckdb.InterruptException as e:
            raise ExecutionError(f"query exceeded the {self.timeout_s:.0f}s time limit") from e
        except duckdb.Error as e:
            raise ExecutionError(str(e).splitlines()[0][:500]) from e
        finally:
            timer.cancel()
            cur.close()
        truncated = len(rows) > self.max_rows
        return QueryResult(guarded.sql, columns, rows[: self.max_rows],
                           (time.perf_counter() - t0) * 1000, truncated)
