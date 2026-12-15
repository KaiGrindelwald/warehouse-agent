import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")


@pytest.fixture(autouse=True)
def fresh_streamlit_cache():
    import streamlit as st
    st.cache_resource.clear()      # each test gets its own agent, not the previous test's
    yield
    st.cache_resource.clear()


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


def test_demo_session_limit(settings, embedder, monkeypatch, tmp_path):
    from pathlib import Path
    from warehouse_agent import factory
    from warehouse_agent.llm.fake import FakeLLM

    def handler(role, msgs, model):
        if role == "planner":
            return {"standalone_question": "q", "needs_sql": True, "needs_docs": False, "doc_query": ""}
        if role == "sql":
            return {"sql": "SELECT count(*) AS n FROM dim_store"}
        return {"answer": "There are 27 stores [SQL].", "citations": ["SQL"]}

    agent = factory.build_agent(settings, FakeLLM(handler), embedder)
    monkeypatch.setattr(factory, "build_agent", lambda *a, **k: agent)
    monkeypatch.setenv("DEMO_SESSION_LIMIT", "1")
    monkeypatch.chdir(tmp_path)
    app = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = st_testing.AppTest.from_file(str(app), default_timeout=60)
    at.run()
    at.chat_input[0].set_value("How many stores?").run()
    at.chat_input[0].set_value("And again?").run()
    assert not at.exception
    assert any("questions per visit" in i.value for i in at.info)
    assert len(agent.llm.calls) == 3          # only the first question reached the model
