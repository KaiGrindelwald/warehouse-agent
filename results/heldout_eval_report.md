# Evaluation report: held-out set (20 questions written after development, second of two runs; first run: agent 13/14, baseline 11/14)

Planner model: `openai/gpt-oss-20b` · SQL/answer model: `openai/gpt-oss-120b` · reasoning effort: low · generated 2026-12-15 07:27

## End-to-end accuracy

| System | SQL (n) | Hybrid docs+SQL (n) | Execution accuracy | Docs answers | Guardrails | LLM calls/q | Tokens/q | Median latency |
|---|---|---|---|---|---|---|---|---|
| baseline | 8/8 (100%) | 3/6 (50%) | 78.6% | n/a | n/a | 1.0 | 2035 | 2.7 s |
| agent | 8/8 (100%) | 6/6 (100%) | 100.0% | 5/5 (100%) | 1/1 (100%) | 1.9 | 2250 | 2.8 s |

Agent: 0 SQL questions needed a repair round; 0 of those ended correct. Docs answers with an ungrounded number: 0.

### By difficulty (SQL + hybrid)

| System | easy | medium | hard |
|---|---|---|---|
| baseline | 2/2 | 5/8 | 4/4 |
| agent | 2/2 | 8/8 | 4/4 |

## Retrieval (embedder `BAAI/bge-small-en-v1.5`, vector index `hnsw`)

| Ranker | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 0.91 | 1.00 | 1.00 | 0.955 |
| dense | 0.91 | 0.91 | 1.00 | 0.927 |
| hybrid | 1.00 | 1.00 | 1.00 | 1.000 |

Schema retrieval: all gold tables retrieved for 14/14 SQL questions, 5.8 of 9 tables per prompt on average.

Scoring: execution accuracy compares query results with the gold query's results (row counts equal, every gold column matched, numbers within 0.1%); see `eval/scoring.py`.
