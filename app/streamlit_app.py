"""Chat UI over the agent: answer, SQL, result table/chart, sources, and a step trace.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from warehouse_agent import factory

EXAMPLES = [
    "What was net revenue in FY2026 Q1?",
    "Which regions missed their on-time delivery target in FY2026?",
    "What was the CarePlus attach rate in each store region in FY2026?",
    "How many Business orders had a discount that required approval but had no approval reference?",
    "What is the return window for Gold members?",
]

st.set_page_config(page_title="Warehouse agent", layout="wide")


@st.cache_resource(show_spinner="Loading indexes...")
def get_agent():
    return factory.build_agent()


def show_result(r: dict) -> None:
    st.markdown(r["answer"])
    if r.get("refused"):
        st.caption("Blocked by guardrails: no model call or query was made.")
        return
    if r.get("ungrounded"):
        st.warning(f"Numbers not found in the evidence: {', '.join(r['ungrounded'])}")
    if r.get("sql"):
        with st.expander(f"SQL ({r['attempts']} attempt{'s' if r['attempts'] != 1 else ''})"):
            st.code(r["sql"], language="sql")
    if r.get("rows"):
        df = pd.DataFrame(r["rows"], columns=r["columns"])
        with st.expander(f"Result ({len(df)} rows)", expanded=len(df) > 1):
            st.dataframe(df, use_container_width=True, hide_index=True)
            num = df.select_dtypes("number").columns
            if len(df.columns) == 2 and len(num) == 1 and 1 < len(df) <= 40:
                st.bar_chart(df.set_index(df.columns[0] if df.columns[0] not in num else df.columns[1]))
    if r.get("docs"):
        with st.expander(f"Sources ({len(r['docs'])} passages)"):
            for d in r["docs"]:
                st.markdown(f"**{d['id']}** · `{d['doc_id']}` › {d['section'] or 'intro'}")
                st.caption(d["text"][:600])
    t = r["trace"]
    with st.expander(f"Trace · {t['total_ms']/1000:.1f} s · {t['tokens']['prompt'] + t['tokens']['completion']} tokens"):
        st.dataframe(pd.DataFrame([{
            "step": s["name"], "ms": s["latency_ms"], "model": s["model"] or "",
            "tokens in": s["prompt_tokens"], "tokens out": s["completion_tokens"],
            "cached": s["cached"], "error": s["error"] or "",
        } for s in t["spans"]]), use_container_width=True, hide_index=True)
        st.caption(f"trace id {t['trace_id']}")


def main() -> None:
    if "session" not in st.session_state:
        st.session_state.session = uuid.uuid4().hex[:8]
        st.session_state.messages = []

    agent = get_agent()
    with st.sidebar:
        st.header("Warehouse agent")
        st.caption(f"Planner: `{agent.s.planner_model}`  \nSQL and answers: `{agent.s.model}`  \n"
                   f"Vector index: `{agent.docs.index.store.backend}`  \nEmbedder: `{agent.docs.index.embedder.name}`")
        if st.button("New conversation"):
            st.session_state.session = uuid.uuid4().hex[:8]
            st.session_state.messages = []
            st.rerun()
        st.subheader("Try")
        for ex in EXAMPLES:
            if st.button(ex, use_container_width=True):
                st.session_state.pending = ex

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            show_result(m["result"]) if m["role"] == "assistant" else st.markdown(m["content"])

    question = st.chat_input("Ask about sales, returns, deliveries, support or policies") or st.session_state.pop("pending", None)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.status("Working...", expanded=False) as status:
                final = None
                for ev in agent.stream(question, st.session_state.session):
                    if ev["event"] == "step":
                        status.write(f"{ev['step']} · {ev['latency_ms'] or 0:.0f} ms")
                    else:
                        final = ev["result"]
                status.update(label="Done", state="complete")
            show_result(final)
        st.session_state.messages.append({"role": "assistant", "result": final})


main()
