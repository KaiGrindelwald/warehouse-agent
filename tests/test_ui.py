import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")


def test_streamlit_app_answers_a_question(settings, embedder, monkeypatch):
    from warehouse_agent import factory
    from warehouse_agent.llm.fake import FakeLLM

    def handler(role, msgs, model):
        if role == "planner":
            return {"standalone_question": "stores per region", "needs_sql": True, "needs_docs": False, "doc_query": ""}
        if role == "sql":
            return {"sql": "SELECT region, count(*) AS stores FROM dim_store GROUP BY 1"}
        return {"answer": "Three regions [SQL].", "citations": ["SQL"]}

    agent = factory.build_agent(settings, FakeLLM(handler), embedder)
    monkeypatch.setattr(factory, "build_agent", lambda *a, **k: agent)
    from pathlib import Path
    app = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = st_testing.AppTest.from_file(str(app), default_timeout=60)
    at.run()
    at.chat_input[0].set_value("How many stores are in each region?").run()
    assert not at.exception
    assert any("Three regions" in m.value for m in at.markdown)
