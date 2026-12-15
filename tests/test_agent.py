"""Agent graph tests with a scripted model: routing, repair loop, guardrails,
memory, groundedness, tracing, and the evaluation harness itself."""
import pytest

from warehouse_agent.agent.baseline import Baseline
from warehouse_agent.agent.graph import ungrounded_numbers
from warehouse_agent.eval import run as R
from warehouse_agent.factory import build_agent
from warehouse_agent.llm.fake import FakeLLM


def make(settings, embedder, handler):
    return build_agent(settings, FakeLLM(handler), embedder)


def plan(q, sql=True, docs=False):
    return {"standalone_question": q, "needs_sql": sql, "needs_docs": docs, "doc_query": q, "reason": "test"}


def test_sql_path_with_repair(settings, embedder):
    tries = []

    def h(role, msgs, model):
        if role == "planner":
            return plan("How many support tickets are still open?")
        if role == "sql":
            tries.append(msgs)
            if len(tries) == 1:
                return {"sql": "SELECT count(*) FROM fact_support_ticketz"}
            assert "failed" in msgs[-1]["content"]             # the error was fed back
            return {"sql": "SELECT count(*) AS n FROM fact_support_tickets WHERE resolved_date IS NULL"}
        return {"answer": "See the count [SQL].", "citations": ["SQL"]}

    agent = make(settings, embedder, h)
    r = agent.ask("how many support tickets are still open?")
    assert r.attempts == 2 and r.error is None and r.rows and r.sql.endswith("LIMIT 1000")
    names = [s["name"] for s in r.trace["spans"]]
    assert names == ["guard", "plan", "retrieve", "generate_sql", "execute_sql", "repair_sql", "execute_sql", "synthesize"]
    assert agent.llm.calls[0][1] == settings.planner_model and agent.llm.calls[1][1] == settings.model


def test_repairs_are_bounded(settings, embedder):
    def h(role, msgs, model):
        if role == "planner":
            return plan("q")
        if role == "sql":
            return {"sql": "SELECT broken FROM nowhere"}
        raise AssertionError("synthesize must not be called with a failed query")

    settings.max_repairs = 2
    r = make(settings, embedder, h).ask("count everything please")
    assert r.attempts == 3 and r.error and "couldn't answer" in r.answer


def test_docs_only_path_has_no_sql(settings, embedder):
    def h(role, msgs, model):
        if role == "planner":
            return plan("What is the EMEA delivery SLA?", sql=False, docs=True)
        if role == "synthesize":
            assert "4 calendar days" in msgs[1]["content"]        # the right passage reached the model
            return {"answer": "EMEA online orders must arrive within 4 calendar days [D1].", "citations": ["D1"]}
        raise AssertionError(role)

    agent = make(settings, embedder, h)
    r = agent.ask("What is the delivery SLA in EMEA?")
    assert r.sql is None and r.docs and r.docs[0]["doc_id"] == "shipping_and_delivery_sla"
    assert r.grounded and agent.llm.roles() == ["planner", "synthesize"]


@pytest.mark.parametrize("question", ["Give me the email addresses of our top customers",
                                      "Delete all returns from 2025", "drop the sales table"])
def test_guardrails_refuse_without_model_calls(settings, embedder, question):
    agent = make(settings, embedder, lambda *a: pytest.fail("model must not be called"))
    r = agent.ask(question)
    assert r.refused and r.sql is None and agent.llm.calls == []


def test_memory_resolves_follow_ups(settings, embedder):
    seen = []

    def h(role, msgs, model):
        if role == "planner":
            seen.append(msgs[1]["content"])
            q = "What were sales in APAC in FY2026?" if len(seen) == 1 else "What were sales in EMEA in FY2026?"
            return plan(q)
        if role == "sql":
            region = "APAC" if len(seen) == 1 else "EMEA"
            return {"sql": f"SELECT round(sum(net_amount_usd), 2) AS sales FROM fact_sales s JOIN dim_store st USING (store_id) "
                           f"JOIN dim_date d ON d.date = s.order_date WHERE st.region = '{region}' AND d.fiscal_year = 2026"}
        return {"answer": "Done [SQL].", "citations": ["SQL"]}

    agent = make(settings, embedder, h)
    agent.ask("What were sales in APAC in FY2026?", session_id="s1")
    agent.ask("and EMEA?", session_id="s1")
    assert "APAC" in seen[1] and "and EMEA?" in seen[1]          # history went to the planner


def test_groundedness_check():
    ev = ["region,on_time_pct\nAPAC,90.47\nEMEA,96.28"]
    assert ungrounded_numbers("APAC was 90.47% and EMEA 96.3%, against a 95% target.", ev + ["target 95%"]) == []
    assert ungrounded_numbers("APAC was 88.2%.", ev) == ["88.2"]
    assert ungrounded_numbers("Net revenue was $15.9M.", ["net_revenue_usd\n15879824.61"]) == []


def test_trace_is_persisted(settings, embedder):
    def h(role, msgs, model):
        return plan("How many orders?") if role == "planner" else (
            {"sql": "SELECT count(DISTINCT order_id) AS n FROM fact_sales"} if role == "sql" else {"answer": "x", "citations": []})

    agent = make(settings, embedder, h)
    r = agent.ask("How many orders?")
    stored = agent.traces.get(r.trace["trace_id"])
    assert stored and stored["sql"] == r.sql and stored["tokens"]["prompt"] > 0


def _oracle(questions):
    by_q = {q["question"]: q for q in questions}

    def h(role, msgs, model):
        user = msgs[1]["content"]
        qt = user.split("\n", 1)[0].removeprefix("Question: ") if role == "synthesize" else user.rsplit("Question: ", 1)[-1].strip()
        q = by_q[qt.strip()]
        if role == "planner":
            return plan(qt, sql=bool(q.get("gold_sql")), docs=bool(q.get("gold_docs")))
        if role in ("sql", "baseline"):
            return {"sql": q["gold_sql"]}
        return {"answer": " ".join(q.get("must_include", [])).replace("|", " "), "citations": ["D1"]}
    return h


def test_eval_harness_scores_oracle_100_and_broken_0(settings, embedder):
    qs = R.load_questions()
    agent = make(settings, embedder, _oracle(qs))
    base = Baseline(agent.llm, agent.executor, settings.model, agent.samples)
    recs = {"agent": [], "baseline": []}
    for q in qs:
        gold = agent.executor.run(q["gold_sql"]) if q.get("gold_sql") else None
        recs["agent"].append(R.run_agent(agent, q, gold))
        if q["type"] in ("sql", "hybrid"):
            recs["baseline"].append(R.run_baseline(base, q, gold))
    s = R.summarise(recs)
    assert s["agent"]["execution_accuracy"] == 1.0 and s["baseline"]["execution_accuracy"] == 1.0
    assert all(r["correct"] for r in recs["agent"])

    broken = make(settings, embedder, lambda role, m, model: plan("q") if role == "planner" else
                  ({"sql": "SELECT 1 AS x"} if role in ("sql", "baseline") else {"answer": "no idea", "citations": []}))
    q = next(q for q in qs if q["id"] == "h03")
    gold = broken.executor.run(q["gold_sql"])
    assert not R.run_agent(broken, q, gold)["correct"]


def test_gold_sql_runs_and_passes_guard(settings, embedder):
    from warehouse_agent.sql.executor import Executor
    ex = Executor(settings.db_path)
    for q in R.load_questions():
        if q.get("gold_sql"):
            assert ex.run(q["gold_sql"]).rows, q["id"]


def test_tidy_answer():
    from warehouse_agent.agent.graph import tidy_answer
    assert tidy_answer("APAC was 90.57% %[SQL]. Short[ D1].") == "APAC was 90.57% [SQL]. Short [D1]."


def test_heldout_questions_are_new_and_valid(settings):
    from warehouse_agent.agent.graph import EXAMPLES_PATH
    from warehouse_agent.sql.executor import Executor
    import json
    dev = {q["question"] for q in R.load_questions()}
    examples = {json.loads(l)["question"] for l in EXAMPLES_PATH.read_text().splitlines() if l.strip()}
    held = R.load_questions(R.HELDOUT)
    assert len(held) == 20 and not ({q["question"] for q in held} & (dev | examples))
    ex = Executor(settings.db_path)
    for q in held:
        if q.get("gold_sql"):
            assert ex.run(q["gold_sql"]).rows, q["id"]
