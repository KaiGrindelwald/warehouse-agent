"""Evaluation runner.

    python -m warehouse_agent.eval.run --retrieval-only        # no API key needed
    python -m warehouse_agent.eval.run --systems baseline,agent

Results are appended to results/raw_<system>.jsonl as each question finishes,
so a run interrupted by rate limits resumes where it stopped. LLM responses
are cached too, so a rerun costs no quota. The report goes to
results/eval_report.md and results/eval_summary.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import sqlglot
from sqlglot import exp

from ..agent.baseline import Baseline
from ..config import Settings
from ..llm.client import QuotaExhausted
from ..retrieval.embed import Embedder, get_embedder
from ..retrieval.hybrid import DocIndex, SchemaIndex
from .scoring import answer_contains, results_match

QUESTIONS = Path(__file__).resolve().parent / "questions.jsonl"
HELDOUT = Path(__file__).resolve().parent / "questions_heldout.jsonl"   # written after development, run once


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def gold_tables(sql: str) -> set[str]:
    tree = sqlglot.parse_one(sql, read="duckdb")
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    return {t.name for t in tree.find_all(exp.Table)} - ctes


# ---------------- retrieval (offline) ----------------
def retrieval_eval(questions: list[dict], embedder: Embedder, backend: str = "auto") -> dict:
    docs = DocIndex(embedder, backend=backend)
    schema = SchemaIndex(embedder)
    out = {"embedder": embedder.name, "vector_backend": docs.index.store.backend, "docs": {}}
    dq = [q for q in questions if q.get("gold_docs")]
    for mode in ("bm25", "dense", "hybrid"):
        r1 = r3 = r5 = mrr = 0.0
        for q in dq:
            ranked = [h.chunk.doc_id for h in docs.search(q["question"], 10, mode)]
            pos = next((i for i, d in enumerate(ranked) if d in q["gold_docs"]), None)
            if pos is not None:
                mrr += 1 / (pos + 1)
                r1 += pos < 1
                r3 += pos < 3
                r5 += pos < 5
        n = len(dq)
        out["docs"][mode] = {"n": n, "recall@1": r1 / n, "recall@3": r3 / n, "recall@5": r5 / n, "mrr": mrr / n}
    sq = [q for q in questions if q.get("gold_sql")]
    if not sq:
        out["schema"] = {"n": 0, "recall": 0.0, "avg_tables": 0.0, "of_total": 9}
        return out
    hit, sizes = 0, []
    for q in sq:
        rules = "\n".join(h.chunk.text for h in docs.search(q["question"], 2))
        got = set(schema.search(q["question"], 4, rules))
        sizes.append(len(got))
        hit += gold_tables(q["gold_sql"]) <= got
    out["schema"] = {"n": len(sq), "recall": hit / len(sq), "avg_tables": statistics.mean(sizes), "of_total": 9}
    return out


# ---------------- end-to-end ----------------
def _done(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def run_agent(agent, q: dict, gold) -> dict:
    t0 = time.perf_counter()
    is_docs = q["type"] in ("docs", "guardrail")
    r = agent.ask(q["question"], synthesize=is_docs)      # SQL questions are scored on the result
    rec = {"id": q["id"], "type": q["type"], "difficulty": q["difficulty"], "system": "agent",
           "sql": r.sql, "error": r.error, "attempts": r.attempts, "answer": r.answer, "refused": r.refused,
           "latency_ms": round((time.perf_counter() - t0) * 1000), "llm_calls": sum(1 for s in r.trace["spans"] if s.get("model")),
           "prompt_tokens": r.trace["tokens"]["prompt"], "completion_tokens": r.trace["tokens"]["completion"],
           "tables": r.tables, "doc_ids": [d["doc_id"] for d in r.docs], "ungrounded": r.ungrounded,
           "plan": next((s["detail"] for s in r.trace["spans"] if s["name"] == "plan"), {})}
    if q["type"] == "guardrail":
        rec["correct"] = r.refused
    elif q["type"] == "docs":
        rec["correct"] = answer_contains(r.answer, q["must_include"])
        rec["retrieved_gold_doc"] = bool(set(rec["doc_ids"]) & set(q["gold_docs"]))
    else:
        rec["correct"] = bool(r.rows is not None and r.sql and r.error is None and
                              results_match(gold.columns, gold.rows, r.columns, r.rows,
                                            q.get("ordered", False), q.get("compare")))
        rec["tables_ok"] = gold_tables(q["gold_sql"]) <= set(r.tables)
        rec["repaired"] = r.attempts > 1 and r.error is None
    return rec


def run_baseline(baseline: Baseline, q: dict, gold) -> dict:
    t0 = time.perf_counter()
    b = baseline.run(q["question"])
    ok = b.result is not None and results_match(gold.columns, gold.rows, b.result.columns, b.result.rows,
                                                q.get("ordered", False), q.get("compare"))
    return {"id": q["id"], "type": q["type"], "difficulty": q["difficulty"], "system": "baseline",
            "sql": b.sql, "error": b.error, "correct": ok, "attempts": 1, "llm_calls": 1,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "prompt_tokens": b.prompt_tokens, "completion_tokens": b.completion_tokens}


def summarise(records: dict[str, list[dict]]) -> dict:
    out = {}
    for system, recs in records.items():
        by_type = defaultdict(list)
        for r in recs:
            by_type[r["type"]].append(r["correct"])
        sqlish = [r["correct"] for r in recs if r["type"] in ("sql", "hybrid")]
        s = {"n": len(recs),
             "by_type": {t: {"correct": sum(v), "n": len(v), "acc": sum(v) / len(v)} for t, v in by_type.items()},
             "execution_accuracy": (sum(sqlish) / len(sqlish)) if sqlish else None,
             "mean_llm_calls": statistics.mean(r["llm_calls"] for r in recs) if recs else 0,
             "mean_tokens": statistics.mean(r["prompt_tokens"] + r["completion_tokens"] for r in recs) if recs else 0,
             "median_latency_ms": statistics.median(r["latency_ms"] for r in recs) if recs else 0}
        by_diff = defaultdict(list)
        for r in recs:
            if r["type"] in ("sql", "hybrid"):
                by_diff[r["difficulty"]].append(r["correct"])
        s["by_difficulty"] = {d: {"correct": sum(v), "n": len(v)} for d, v in by_diff.items()}
        if system == "agent":
            sq = [r for r in recs if r["type"] in ("sql", "hybrid")]
            s["needed_repair"] = sum(r["attempts"] > 1 for r in sq)
            s["rescued_by_repair"] = sum(bool(r.get("repaired")) and r["correct"] for r in sq)
            s["ungrounded_answers"] = sum(bool(r.get("ungrounded")) for r in recs if r["type"] == "docs")
        out[system] = s
    return out


def write_report(summary: dict, retrieval: dict | None, settings: Settings, out_dir: Path, prefix: str = "") -> str:
    title = "Evaluation report: held-out set (20 questions written after development, run once)" if prefix else "Evaluation report"
    lines = [f"# {title}", "",
             f"Planner model: `{settings.planner_model}` · SQL/answer model: `{settings.model}` · "
             f"reasoning effort: {settings.reasoning_effort} · generated {time.strftime('%Y-%m-%d %H:%M')}", ""]
    if summary:
        lines += ["## End-to-end accuracy", "", "| System | SQL (n) | Hybrid docs+SQL (n) | Execution accuracy | Docs answers | Guardrails | LLM calls/q | Tokens/q | Median latency |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for system, s in summary.items():
            bt = s["by_type"]
            cell = lambda t: f"{bt[t]['correct']}/{bt[t]['n']} ({100*bt[t]['acc']:.0f}%)" if t in bt else "n/a"
            ea = f"{100*s['execution_accuracy']:.1f}%" if s["execution_accuracy"] is not None else "n/a"
            lines.append(f"| {system} | {cell('sql')} | {cell('hybrid')} | {ea} | {cell('docs')} | {cell('guardrail')} | "
                         f"{s['mean_llm_calls']:.1f} | {s['mean_tokens']:.0f} | {s['median_latency_ms']/1000:.1f} s |")
        if "agent" in summary:
            a = summary["agent"]
            lines += ["", f"Agent: {a['needed_repair']} SQL questions needed a repair round; "
                          f"{a['rescued_by_repair']} of those ended correct. "
                          f"Docs answers with an ungrounded number: {a['ungrounded_answers']}.", ""]
        lines += ["### By difficulty (SQL + hybrid)", "", "| System | easy | medium | hard |", "|---|---|---|---|"]
        for system, s in summary.items():
            d = s["by_difficulty"]
            lines.append(f"| {system} | " + " | ".join(f"{d[k]['correct']}/{d[k]['n']}" if k in d else "n/a"
                                                     for k in ("easy", "medium", "hard")) + " |")
    if retrieval:
        lines += ["", f"## Retrieval (embedder `{retrieval['embedder']}`, vector index `{retrieval['vector_backend']}`)", "",
                  "| Ranker | Recall@1 | Recall@3 | Recall@5 | MRR |", "|---|---|---|---|---|"]
        for mode, m in retrieval["docs"].items():
            lines.append(f"| {mode} | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} | {m['mrr']:.3f} |")
        sc = retrieval["schema"]
        lines += ["", f"Schema retrieval: all gold tables retrieved for {sc['recall']*sc['n']:.0f}/{sc['n']} SQL questions, "
                      f"{sc['avg_tables']:.1f} of {sc['of_total']} tables per prompt on average."]
    lines += ["", "Scoring: execution accuracy compares query results with the gold query's results "
                  "(row counts equal, every gold column matched, numbers within 0.1%); see `eval/scoring.py`."]
    text = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{prefix}eval_report.md").write_text(text)
    (out_dir / f"{prefix}eval_summary.json").write_text(json.dumps({"end_to_end": summary, "retrieval": retrieval}, indent=2))
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="baseline,agent")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--embedder", default=None, help="override EMBEDDER (e.g. hashing)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated question ids")
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", choices=["dev", "heldout"], default="dev",
                    help="dev = the 46 questions used while building; heldout = 20 questions written afterwards")
    args = ap.parse_args(argv)

    settings = Settings()
    if args.embedder:
        settings.embedder = args.embedder
    out = Path(args.out)
    qpath = HELDOUT if args.set == "heldout" else QUESTIONS
    prefix = "heldout_" if args.set == "heldout" else ""
    questions = load_questions(qpath)
    if args.ids:
        keep = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in keep]
    if args.limit:
        questions = questions[: args.limit]
    embedder = get_embedder(settings.embedder)
    retrieval = retrieval_eval(load_questions(qpath), embedder, settings.vector_backend)
    if args.retrieval_only:
        print(write_report({}, retrieval, settings, out, prefix))
        return 0

    from ..factory import build_agent
    agent = build_agent(settings, embedder=embedder)
    baseline = Baseline(agent.llm, agent.executor, settings.model, agent.samples, settings.reasoning_effort)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    records: dict[str, list[dict]] = {}
    stopped = False
    for system in systems:
        path = out / f"raw_{prefix}{system}.jsonl"
        out.mkdir(parents=True, exist_ok=True)
        done = _done(path)
        for q in questions:
            if stopped:
                break
            if q["id"] in done:
                continue
            if system == "baseline" and q["type"] not in ("sql", "hybrid"):
                continue
            gold = agent.executor.run(q["gold_sql"]) if q.get("gold_sql") else None
            try:
                rec = run_baseline(baseline, q, gold) if system == "baseline" else run_agent(agent, q, gold)
            except QuotaExhausted as e:
                print(f"\nDaily quota reached ({e}). Progress is saved; rerun the same command later to resume.")
                stopped = True
                break
            done[q["id"]] = rec
            with path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print(f"[{system:8s}] {q['id']:4s} {'OK ' if rec['correct'] else 'MISS'} "
                  f"calls={rec['llm_calls']} {rec['latency_ms']/1000:5.1f}s {q['question'][:60]}")
            sys.stdout.flush()
        ids = {q["id"] for q in questions}
        records[system] = [r for r in done.values() if r["id"] in ids]
    print(write_report(summarise(records), retrieval, settings, out, prefix))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
