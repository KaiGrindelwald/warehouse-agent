import json

from fastapi.testclient import TestClient

from warehouse_agent.api import create_app
from warehouse_agent.factory import build_agent
from warehouse_agent.llm.fake import FakeLLM


def handler(role, msgs, model):
    if role == "planner":
        return {"standalone_question": "How many stores per region?", "needs_sql": True, "needs_docs": False, "doc_query": ""}
    if role == "sql":
        return {"sql": "SELECT region, count(*) AS stores FROM dim_store GROUP BY 1 ORDER BY 1"}
    return {"answer": "APAC has 10, Americas 9 and EMEA 8 stores [SQL].", "citations": ["SQL"]}


def client(settings, embedder):
    return TestClient(create_app(build_agent(settings, FakeLLM(handler), embedder)))


def test_ask_and_trace(settings, embedder):
    c = client(settings, embedder)
    r = c.post("/ask", json={"question": "How many stores per region?", "session_id": "a"}).json()
    assert r["columns"] == ["region", "stores"] and len(r["rows"]) == 3 and r["grounded"]
    t = c.get(f"/traces/{r['trace']['trace_id']}").json()
    assert [s["name"] for s in t["spans"]][-1] == "synthesize"
    assert c.get("/traces/nope").status_code == 404
    assert c.post("/ask", json={"question": "x"}).status_code == 422


def test_stream_emits_steps_then_result(settings, embedder):
    c = client(settings, embedder)
    with c.stream("POST", "/ask/stream", json={"question": "How many stores per region?"}) as resp:
        events = [json.loads(l[6:]) for l in resp.iter_lines() if l.startswith("data: ")]
    steps = [e["step"] for e in events if e["event"] == "step"]
    assert steps == ["guard", "plan", "retrieve", "generate_sql", "execute_sql", "synthesize"]
    assert events[-1]["event"] == "result" and events[-1]["result"]["rows"]
