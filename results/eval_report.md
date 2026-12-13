# Evaluation report

Planner model: `openai/gpt-oss-20b` · SQL/answer model: `openai/gpt-oss-120b` · reasoning effort: low · generated 2026-12-13 03:17

## End-to-end accuracy

| System | SQL (n) | Hybrid docs+SQL (n) | Execution accuracy | Docs answers | Guardrails | LLM calls/q | Tokens/q | Median latency |
|---|---|---|---|---|---|---|---|---|
| baseline | 16/18 (89%) | 4/12 (33%) | 66.7% | n/a | n/a | 1.0 | 2053 | 0.9 s |
| agent | 18/18 (100%) | 11/12 (92%) | 96.7% | 12/14 (86%) | 2/2 (100%) | 1.9 | 2110 | 1.8 s |

Agent: 1 SQL questions needed a repair round; 1 of those ended correct. Docs answers with an ungrounded number: 0.

### By difficulty (SQL + hybrid)

| System | easy | medium | hard |
|---|---|---|---|
| baseline | 7/7 | 11/15 | 2/8 |
| agent | 7/7 | 15/15 | 7/8 |

## Retrieval (embedder `BAAI/bge-small-en-v1.5`, vector index `hnsw`)

| Ranker | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 0.96 | 1.00 | 1.00 | 0.981 |
| dense | 0.96 | 0.96 | 1.00 | 0.969 |
| hybrid | 0.96 | 1.00 | 1.00 | 0.981 |

Schema retrieval: all gold tables retrieved for 29/30 SQL questions, 5.5 of 9 tables per prompt on average.

Scoring: execution accuracy compares query results with the gold query's results (row counts equal, every gold column matched, numbers within 0.1%); see `eval/scoring.py`.
