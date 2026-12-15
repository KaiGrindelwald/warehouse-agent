# Polish pass (Dec 2026)

Test suite: 62 passed / 1 skipped / 4,383 warnings before → 71 passed / 1 skipped / 0 warnings after.

## Fixed

### 1. PII guard bypass (security, important)
The SQL guard blocked `email`/`phone` by column name and `SELECT *` on `dim_customer`, but DuckDB has
other ways to read a whole row. All of these returned customer email and phone:

| Query | Why it got through |
|---|---|
| `SELECT c FROM dim_customer c` | a table alias used as a column is the whole row as a STRUCT |
| `SELECT dim_customer FROM dim_customer` | same, by table name |
| `SELECT to_json(c) FROM dim_customer c` | row → JSON string |
| `SELECT COLUMNS('e.*') FROM dim_customer` | regex column expansion; no column named `email` in the tree |
| `SELECT COLUMNS(*) FROM dim_customer` | star expansion that isn't an `exp.Star` |

Fix, in two layers:
- `sql/executor.py`: every table with PII columns is shadowed by a TEMP view (`SELECT * EXCLUDE (email, phone)`).
  Unqualified names resolve to the temp schema first, so the restricted columns are not in the relation a
  query reads, whatever syntax it uses. The guard is now a usability layer (clear repair messages for the
  model), not the only line of defence.
- `sql/guard.py`: rejects whole-row references and `COLUMNS(...)` on tables with restricted columns, and
  schema-qualified references to them (`main.dim_customer` would bypass the temp view).
- Tests: 7 new blocked queries, plus tests that the columns are unreachable through the raw connection
  and that joins through `dim_customer` still work.

Note: I tried `SET lock_configuration = true` too, but DuckDB shares one database instance per file within a
process, so locking it breaks every later connection. Not needed: `enable_external_access` can't be re-enabled
while the database is open, and the guard rejects `SET`/`PRAGMA`.

### 2. `/traces?n=` was unbounded
Now `1 ≤ n ≤ 200`.

### 3. pandas 3 deprecation
`Timestamp.dayofweek` → `day_of_week` in the data generator (was 4,383 warnings per test run).

## Not changed, but know this before an interview

- Public deployment: `/ask` has no auth or rate limit (the Streamlit demo has per-session limits; the API
  doesn't), and `/traces` returns every user's questions. Fine for a demo behind Streamlit; put auth on the
  API before exposing it.
- The groundedness check (`ungrounded_numbers`) flags numbers not found in the evidence but doesn't block the
  answer; the UI shows the flag. Expect "why not regenerate?": the answer is cost and latency, and a repair loop
  on synthesis is the natural v2.
- Held-out accuracy is reported as 13–14/14 because runs vary. Be ready to explain why execution accuracy
  (compare result sets) beats exact-match SQL, and how `scoring.py` handles column order and float tolerance.
- Rules-aware schema retrieval (search the schema twice: question alone, and question + retrieved policy text)
  is the most original idea here; it's what finds `fact_returns` for "net revenue". Lead with it.

## Likely interview questions
1. Why LangGraph over a single prompt? (explicit repair loop, per-step tracing, conditional routing)
2. How do you stop the model writing to the database? (parse-tree guard + read-only connection + no external access)
3. How did you evaluate, and how do you know the scorer is right? (oracle model scores 100%, broken model 0%)
4. BM25 + dense + RRF: why fuse ranks instead of scores?
5. What fails today? (the 1/14 held-out miss: a fiscal-year filter copied from a few-shot example)
