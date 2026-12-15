"""Chat UI over the agent: answer, SQL, result table/chart, sources, and a step trace.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

import sys

import pandas as pd
import streamlit as st

# Hosted runs (Streamlit Community Cloud) install requirements.txt, not this package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from warehouse_agent import factory  # noqa: E402
from warehouse_agent.llm.client import LLMError, QuotaExhausted  # noqa: E402

# Public-demo limits (0 = unlimited). A shared free-tier API key needs a ceiling.
DAILY_LIMIT = int(os.environ.get("DEMO_DAILY_LIMIT", "0"))
SESSION_LIMIT = int(os.environ.get("DEMO_SESSION_LIMIT", "0"))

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


class DailyCounter:
    """Questions asked today across all visitors, persisted so restarts don't reset it."""

    def __init__(self, path: str = ".cache/demo_usage.json") -> None:
        self.path, self.lock = Path(path), threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict:
        today = time.strftime("%Y-%m-%d")
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            data = {}
        return data if data.get("date") == today else {"date": today, "count": 0}

    def used(self) -> int:
        with self.lock:
            return self._load()["count"]

    def take(self) -> bool:
        with self.lock:
            data = self._load()
            if DAILY_LIMIT and data["count"] >= DAILY_LIMIT:
                return False
            data["count"] += 1
            self.path.write_text(json.dumps(data))
            return True


@st.cache_resource
def get_counter() -> DailyCounter:
    return DailyCounter()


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
        st.session_state.asked = 0

    agent = get_agent()
    with st.sidebar:
        st.header("Warehouse agent")
        st.caption(f"Planner: `{agent.s.planner_model}`  \nSQL and answers: `{agent.s.model}`  \n"
                   f"Vector index: `{agent.docs.index.store.backend}`  \nEmbedder: `{agent.docs.index.embedder.name}`")
        if DAILY_LIMIT:
            st.caption(f"Public demo: {max(0, DAILY_LIMIT - get_counter().used())} of {DAILY_LIMIT} questions left today. "
                       "Repeated example questions are answered from cache.")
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
    if question and SESSION_LIMIT and st.session_state.asked >= SESSION_LIMIT:
        st.info(f"This demo allows {SESSION_LIMIT} questions per visit. Run it yourself from the GitHub repo for more.")
        question = None
    if question and not get_counter().take():
        st.info("Today's demo budget is used up (the demo runs on a free API tier). Please try again tomorrow, "
                "or run it from the GitHub repo with your own key.")
        question = None
    if question:
        st.session_state.asked = st.session_state.get("asked", 0) + 1
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            final = None
            try:
                with st.status("Working...", expanded=False) as status:
                    for ev in agent.stream(question, st.session_state.session):
                        if ev["event"] == "step":
                            status.write(f"{ev['step']} · {ev['latency_ms'] or 0:.0f} ms")
                        else:
                            final = ev["result"]
                    status.update(label="Done", state="complete")
            except QuotaExhausted:
                st.error("The model provider's free daily quota is used up. Please try again tomorrow.")
            except LLMError as e:
                st.error(f"The model provider returned an error: {str(e)[:200]}")
            if final:
                show_result(final)
        if final:
            st.session_state.messages.append({"role": "assistant", "result": final})


main()
