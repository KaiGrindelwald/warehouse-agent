"""HTTP API.

    uvicorn warehouse_agent.api:app --port 8000

POST /ask            {"question": "...", "session_id": "optional"} -> answer, SQL, rows, citations, trace
POST /ask/stream     same body; server-sent events, one per agent step, then the result
GET  /traces/{id}    a stored trace (latency and tokens per step)
GET  /traces         recent traces
GET  /health
"""
from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .agent.graph import Agent


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    session_id: str | None = Field(default=None, max_length=100)


def create_app(agent: Agent | None = None) -> FastAPI:
    app = FastAPI(title="warehouse-agent")
    state: dict[str, Agent] = {}

    def get_agent() -> Agent:
        if "agent" not in state:
            if agent is not None:
                state["agent"] = agent
            else:
                from .factory import build_agent
                state["agent"] = build_agent()
        return state["agent"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        return get_agent().ask(req.question, req.session_id).to_dict()

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        a = get_agent()

        def events():
            for ev in a.stream(req.question, req.session_id):
                yield f"data: {json.dumps(ev, default=str)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/traces")
    def traces(n: int = Query(20, ge=1, le=200)) -> list[dict]:
        store = get_agent().traces
        return store.recent(n) if store else []

    @app.get("/traces/{trace_id}")
    def trace(trace_id: str) -> dict:
        store = get_agent().traces
        found = store.get(trace_id) if store else None
        if not found:
            raise HTTPException(404, "trace not found")
        return found

    return app


app = create_app()
