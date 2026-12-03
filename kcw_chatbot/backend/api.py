from __future__ import annotations

import os
import threading
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from kcw_agentic_tools import WEB_FETCH_TOOL, WEB_SEARCH_TOOL, make_web_tool_executor
from pydantic import BaseModel

from .chatbot import ChatReply, Chatbot

app = FastAPI(title="kcw_chatbot")

# The frontend dev server runs on a different origin (Vite on :5173); allow it
# to call this API directly instead of needing a dev proxy.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Composition root: this is the one place allowed to read GENAI_API_HOST/
# GENAI_API_KEY/KCW_AGENT_CACHE_DB from the environment. Everything
# downstream (Chatbot, Orchestrator) takes them as required, explicit
# arguments - no fallback.
_GENAI_HOST = os.environ["GENAI_API_HOST"]
_GENAI_KEY = os.environ["GENAI_API_KEY"]
_CACHE_DB = os.environ["KCW_AGENT_CACHE_DB"]

_sessions: dict[str, Chatbot] = {}
_session_locks: dict[str, threading.Lock] = {}
_registry_lock = threading.Lock()


class CreateSessionRequest(BaseModel):
    persona: str | None = None
    guardrails: str | None = None
    model: str | None = None
    judge_model: str | None = None
    enable_web_search: bool = True


class CreateSessionResponse(BaseModel):
    session_id: str


class MessageRequest(BaseModel):
    message: str


class MessageResponse(BaseModel):
    text: str
    source: str
    tags: list[str]


class HistoryTurn(BaseModel):
    role: str
    content: str


def _get_chatbot_and_lock(session_id: str) -> tuple[Chatbot, threading.Lock]:
    with _registry_lock:
        chatbot = _sessions.get(session_id)
        if chatbot is None:
            raise HTTPException(status_code=404, detail=f"No session '{session_id}'")
        return chatbot, _session_locks[session_id]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/sessions", response_model=CreateSessionResponse)
def create_session(request: CreateSessionRequest) -> CreateSessionResponse:
    """Starts a new conversation session and returns its id.

    Every field is optional - omit all of them to get kcw_chatbot's default
    general-purpose persona/guardrails/model, or override any subset per session
    (e.g. a different persona for a different deployment of the same backend).

    Web search is on by default (`enable_web_search`) - Chatbot hardens its
    guardrails automatically whenever any tool is enabled, see chatbot.py.
    """
    session_id = str(uuid.uuid4())
    payload = request.model_dump()
    enable_web_search = payload.pop("enable_web_search")
    overrides = {k: v for k, v in payload.items() if v is not None}

    if enable_web_search:
        overrides["tools"] = [WEB_SEARCH_TOOL, WEB_FETCH_TOOL]
        overrides["tool_executor"] = make_web_tool_executor()

    with _registry_lock:
        _sessions[session_id] = Chatbot(
            session_id=session_id,
            genai_host=_GENAI_HOST,
            genai_key=_GENAI_KEY,
            cache_db=_CACHE_DB,
            **overrides,
        )
        _session_locks[session_id] = threading.Lock()

    return CreateSessionResponse(session_id=session_id)


@app.post("/sessions/{session_id}/messages", response_model=MessageResponse)
def send_message(session_id: str, request: MessageRequest) -> MessageResponse:
    chatbot, lock = _get_chatbot_and_lock(session_id)

    # Serialized per session: chatbot.send is a blocking call, and a session's
    # Chatbot mutates its own history list - concurrent requests for the same
    # session must not interleave.
    with lock:
        reply: ChatReply = chatbot.send(request.message)

    return MessageResponse(text=reply.text, source=reply.source, tags=reply.tags)


@app.get("/sessions/{session_id}/history", response_model=list[HistoryTurn])
def get_history(session_id: str) -> list[HistoryTurn]:
    chatbot, _ = _get_chatbot_and_lock(session_id)
    return [HistoryTurn(role=turn.role, content=turn.content) for turn in chatbot.history]


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    with _registry_lock:
        if session_id not in _sessions:
            raise HTTPException(status_code=404, detail=f"No session '{session_id}'")
        del _sessions[session_id]
        del _session_locks[session_id]

    return {"status": "deleted"}
