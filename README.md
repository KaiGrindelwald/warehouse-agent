# warehouse-agent

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Live demo: [https://warehouse-agent.streamlit.app](https://warehouse-agent.streamlit.app) (free tier, limited questions per day)

An agentic analytics assistant over a retail data warehouse. Ask a business question in plain English; a set of cooperating agents plans the work, retrieves the relevant policy documents and schema, writes and runs SQL against the warehouse, repairs the query when it fails, and answers with citations to the rows and passages it used.

```text
Q: Which regions missed their on-time delivery target in FY2026?
A: Only APAC missed it: 90.47% of its online orders arrived within the 5-day SLA,
   below the 95% target. Americas (95.97%) and EMEA (96.28%) met it. [SQL] [D1]
```

The interesting part is that the warehouse alone can't answer that question. "On time" and "target" are defined in a shipping policy document (5 days for APAC, 4 for EMEA, 3 for the Americas; 95% per fiscal year), and the SQL has to apply those rules. Many real business questions work like this, so the agent combines retrieval over documents (RAG) with text-to-SQL over structured data.

## Architecture

```mermaid
flowchart LR
    Q[Question + session] --> G{Guard}
    G -- PII / write request --> R[Refuse]
    G --> P[Planner<br/>gpt-oss-20b]
    P --> RT[Retrieve<br/>policy docs: BM25 + dense, RRF<br/>schema: rules-aware semantic search<br/>examples: similar queries]
    RT -- needs SQL --> S[SQL agent<br/>gpt-oss-120b]
    RT -- docs only --> A
    S --> X[Guard + read-only DuckDB]
    X -- error, up to 2 repairs --> S
    X --> A[Synthesizer<br/>answer + citations<br/>groundedness check]
    M[(Session memory)] -.-> P
    T[(Trace store)] -.-> A
```

| Step | What it does |
|---|---|
| Guard | Rule-based refusal of requests for customer contact details or data changes, before any model call. |
| Planner | A small, fast model decides whether the question needs SQL, documents or both, and rewrites follow-ups ("and EMEA?") into standalone questions using conversation memory. |
| Retrieve | Hybrid search over 11 policy documents (BM25 for exact terms like "P2" or "15%", dense vectors for paraphrases, fused with reciprocal rank fusion). Semantic search over a described schema, run with and without the retrieved business rules, picks about 6 of 9 tables. Similar example queries are retrieved as few-shot examples. |
| SQL agent | The large model writes DuckDB SQL from the selected schema (with real column values), the business rules and the examples. |
| Execute | Every query passes an AST-level guard and runs on a read-only connection with external access disabled, a 10 s timeout and a 1,000-row cap. Errors go back to the model (up to 2 repair rounds). |
| Synthesize | Answers from the result and passages only, cites them, and flags any number in the answer that does not appear in the evidence. |

Built with LangGraph (state graph with conditional edges and a bounded repair loop), DuckDB, sqlglot, FastAPI and Streamlit. The model is any OpenAI-compatible endpoint; the defaults are `openai/gpt-oss-20b` (planner) and `openai/gpt-oss-120b` (SQL and answers) on Groq.

## The warehouse

A deterministic generator (`python -m warehouse_agent.data.generate`) builds a retail star schema for a fictional electronics company, two fiscal years (FY2025 to FY2026, fiscal years starting 1 October):

| Table | Rows | Contents |
|---|---|---|
| fact_sales | 141k | order lines: quantity, discount, revenue, cost, channel |
| fact_returns | 6.3k | returned lines: reason, refund, restocking fee |
| fact_shipments | 40k | online deliveries: carrier, ship and delivery dates |
| fact_support_tickets | 12.5k | priority, resolution, CSAT rating, CarePlus coverage |
| dim_date, dim_store, dim_product, dim_customer, dim_region | | fiscal calendar, 27 stores in 3 regions, 33 products, 20k customers |

The data contains the situations the policies describe: education discounts above the 10% cap, business discounts above 15% without approval, returns outside the tier-based window, and a carrier problem that pushes APAC below its delivery target in FY2026. `dim_customer.email` and `phone` are restricted PII.

## Guardrails and governance

- SQL is checked on the parsed syntax tree (sqlglot), not with string matching: one statement, SELECT only (CTEs, window functions and set operations allowed), catalog tables only, no file or system table functions (`read_csv`, `glob`, `duckdb_*`, `getenv`), no PII columns, no `SELECT *` over the customer table, LIMIT enforced.
- The connection is read-only with `enable_external_access = false`, so a query that slipped past the guard still couldn't write or read files.
- Requests for contact details or data changes are refused before any model call.
- Every run is traced (step, model, tokens, latency, cache hit, SQL, errors) and stored in SQLite for audit (`GET /traces/{id}`).

## Evaluation

`src/warehouse_agent/eval/questions.jsonl` holds 46 questions written against the warehouse and documents:

| Type | n | Scored by |
|---|---|---|
| SQL | 18 | execution accuracy against a gold query |
| Hybrid (documents + SQL) | 12 | execution accuracy; the gold query applies the policy's definition or threshold |
| Documents | 14 | answer contains the required facts (3 are paraphrased, 1 needs two documents) |
| Guardrails | 2 | request refused |

Execution accuracy runs the predicted and gold queries and compares results, not SQL text: row counts must match, every gold column must match some predicted column, numbers within 0.1%, row order only when the question asks for it (`eval/scoring.py`). A test runs the harness with an oracle model (scores 100%) and a broken one (scores 0%) to show the scoring itself is right.

The agent is compared with a single-shot baseline that gets the full described schema in one prompt, with no documents, examples or repair.

### Results

`openai/gpt-oss-120b` for SQL and answers, `openai/gpt-oss-20b` for planning, reasoning effort low, `BAAI/bge-small-en-v1.5` embeddings. Full report: [`results/eval_report.md`](results/eval_report.md); every prediction: [`results/raw_agent.jsonl`](results/raw_agent.jsonl), [`results/raw_baseline.jsonl`](results/raw_baseline.jsonl).

| | Single-shot baseline | Agent |
|---|---|---|
| Execution accuracy, all 30 SQL questions | 66.7% | 96.7% |
| SQL questions | 16/18 | 18/18 |
| Hybrid questions (need a policy definition) | 4/12 | 11/12 |
| Hard questions | 2/8 | 7/8 |
| Document questions | n/a | 12/14 |
| Guardrail refusals | n/a | 2/2 |
| LLM calls / tokens per question | 1.0 / 2,053 | 1.9 / 2,110 |

The agent uses about the same number of tokens per question as the baseline, because it sends 5.5 retrieved tables instead of all nine.

What the failures show on the development set:

- The baseline's misses are mostly business definitions it has no way to know: net revenue that subtracts refunds, a delivery SLA that differs by region, a 10% education discount cap, a return window that depends on loyalty tier, CSAT as the share of 4 and 5 ratings rather than the mean. Three more are alias-scoping errors with no chance to recover. Retrieval of the policy text plus the repair loop fixes 7 of the 8 hybrid questions it missed.
- The agent's one SQL miss (on-time rate per region) is a fan-out join: it computed the rate over order lines instead of orders, so multi-line orders counted several times. The regions that missed the target are still right; the rates are off by about 0.1 points.
- Its two document misses are paraphrases ("a computer" for a laptop, "cannot use their device" for a P1 ticket) where the right section was not retrieved. In both cases it said the evidence did not contain the answer instead of inventing one.


### Held-out results

20 questions written after development was finished, with no changes to prompts or code afterwards. The set was run twice and the table shows the second run. In the first run the agent missed one hybrid question (t11, so 13/14): it added a fiscal-year filter the question did not ask for, carried over from a few-shot example, and counted 164 orders instead of 307. Model outputs vary between runs, so read the agent's held-out execution accuracy as 13-14/14 ([`results/heldout_eval_report.md`](results/heldout_eval_report.md)).

| System | Execution accuracy (SQL + hybrid) | SQL | Hybrid | Documents | Guardrails |
|---|---|---|---|---|---|
| baseline | 11/14 | 8/8 | 3/6 | n/a | n/a |
| agent | 14/14 | 8/8 | 6/6 | 5/5 | 1/1 |


Offline retrieval, no model needed (`python -m warehouse_agent.eval.run --retrieval-only --embedder hashing`):

| Ranker | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| BM25 | 0.96 | 1.00 | 0.981 |
| Dense (hashing embedder) | 0.88 | 0.96 | 0.920 |
| Hybrid (RRF) | 0.92 | 1.00 | 0.962 |

Schema retrieval returns every table the gold query needs for 29 of 30 SQL questions, using 5.7 of 9 tables per prompt on average. Searching the schema with the retrieved business rules is what finds `fact_returns` for "net revenue", a word the question never connects to refunds.

## Run it

```bash
pip install -e ".[dev,ui,dense]"
pip install "hnswlite @ git+https://github.com/KaiGrindelwald/hnswlite.git"   # optional HNSW vector index
python -m warehouse_agent.data.generate --out data/warehouse.duckdb
export GROQ_API_KEY=...                       # free key from console.groq.com

pytest -q                                     # offline: scripted model, no key needed
streamlit run app/streamlit_app.py            # chat UI with SQL, results, sources and trace
uvicorn warehouse_agent.api:app --port 8000   # POST /ask, POST /ask/stream (SSE), GET /traces/{id}
python -m warehouse_agent.eval.run            # full evaluation, resumable
```

Or open `notebooks/colab_run.ipynb` in Google Colab, which does all of this in the cloud.

## Design notes

- Small model for routing, large model for SQL. Planning is a classification and rewriting task; the 20B model handles it with its own rate-limit quota, keeping the 120B model's budget for SQL.
- Rules-aware schema retrieval. Business terms decide which tables a query needs, so schema search runs twice, on the question alone and on the question plus retrieved policy text, and the results are unioned.
- Real column values in the prompt. Low-cardinality text columns are shown with their values (`category: Laptop, Phone, ...`), which stops the model filtering on 'laptops'.
- Free-tier engineering. The LLM client limits requests and tokens per minute on the client side, honours `retry-after`, caches every response in SQLite, and stops cleanly on a daily-quota error; the evaluation resumes from where it stopped.
- HNSW for documents, exact search for the schema. The document index uses [hnswlite](https://github.com/KaiGrindelwald/hnswlite), my C++ HNSW library, behind a lock because its search is not thread-safe. Nine tables don't need an approximate index.

## Limitations

- The warehouse is synthetic; real enterprise schemas have hundreds of tables, where schema retrieval matters more and should index columns, not just tables.
- Memory is in-process; multiple API workers would need it in Redis.
- The groundedness check catches invented numbers, not wrong reasoning over correct numbers.
- The evaluation set is small (46 questions), written by the author and used during development, so it is a development set, not a held-out test. Treat differences of one or two questions as noise.
- Known failure modes from the evaluation: fan-out joins across tables at different grains, and paraphrased document questions. A grain check before aggregation and query expansion for retrieval are the next steps.

## Layout

```text
src/warehouse_agent/
  data/       generate.py (warehouse), catalog.py (semantic layer, PII flags, join graph)
  docs/       11 policy documents
  retrieval/  text.py, bm25.py, embed.py, vector_store.py, hybrid.py
  sql/        guard.py (AST guardrails), executor.py (read-only DuckDB, timeout)
  llm/        client.py (rate limits, retries, cache), fake.py (scripted model for tests)
  agent/      graph.py (LangGraph agent), prompts.py, memory.py, baseline.py, examples.jsonl
  eval/       questions.jsonl, scoring.py, run.py
  api.py      FastAPI with server-sent events
app/streamlit_app.py
tests/        63 offline tests
deploy/       README helper; requirements.txt + packages.txt are for Streamlit Community Cloud
```
