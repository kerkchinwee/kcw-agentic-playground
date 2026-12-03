# kcw_chatbot

A multi-turn chatbot built on top of `kcw_agent`'s orchestrator. The package is
split into two independent pieces living side by side:

- **`backend/`** - the Python package (`kcw_chatbot`): conversation/session
  management and the HTTP API.
- **`frontend/`** - a mobile-friendly React web UI that talks to the backend over
  HTTP.

## Why a separate layer on top of kcw_agent

`kcw_agent`'s `Orchestrator.run(query=..., config=...)` answers exactly one query
per call - cache lookup, reasoning, judging - with no concept of a multi-turn
conversation. That's deliberate: the orchestrator's job is "answer this one query
well," not "be a chatbot." `kcw_chatbot` adds the piece on top: owning conversation
history per session and turning a sequence of user messages into the single query
string each `run` call actually needs.

## `Chatbot` (`kcw_chatbot/backend/chatbot.py`)

```python
Chatbot(*, session_id, model=..., judge_model=..., persona=..., guardrails=...,
        tools=None, tool_executor=None, max_history_turns=10, agent_id=...,
        genai_host, genai_key, cache_db, **config_kwargs)
chatbot.send(message: str) -> ChatReply  # { text, source, tags }
```

- **One `Orchestrator` per session, built once.** `Chatbot.__init__` constructs a
  single `Orchestrator` and reuses it across every `send()` call for that session's
  lifetime, instead of building a new graph/cache/embedder per message.
- **`genai_host`/`genai_key`/`cache_db` are required, with no env var fallback** -
  `Chatbot` never reads these from the environment itself. `kcw_chatbot/backend/api.py`
  is the one composition root allowed to read `GENAI_API_HOST`/`GENAI_API_KEY`/
  `KCW_AGENT_CACHE_DB` from the environment (once, at module import time), and
  passes the values down explicitly into every `Chatbot(...)` it constructs.
  `agent_id` defaults to `KCW_CHATBOT_AGENT_ID` (or `"kcw_chatbot"`) and is tagged
  on every trace span this session's orchestrator emits.
- **History folding, not native multi-turn support.** Since `Orchestrator.run` has
  no message-history parameter, `Chatbot` keeps its own `list[ChatTurn]` and
  prepends a trimmed transcript (`max_history_turns` turns, default 10) to the new
  message before calling `run`. This is folded into the *query text*, not passed
  as separate messages - from the orchestrator's point of view it's still a single
  query, just one that happens to quote the recent conversation.
- **Scope isolation per session.** Each session gets `scope=f"chat:{session_id}"`,
  so kcw_agent's semantic cache never mixes entries across two different chat
  sessions (see kcw_agent's README on cache isolation).
- **`ChatReply.source`/`tags` are passed straight through** from
  `OrchestratorResponse` - a caller can tell `needs_clarification` (bot is asking
  the user something back) and `needs_human_feedback` (escalated, tagged with why)
  apart from a normal answer, same as talking to kcw_agent directly.
- **Defaults are generic-assistant, not domain-specific** - persona/guardrails
  default to a plain helpful-chatbot persona with baseline guardrails (don't
  fabricate, don't reveal credentials, escalate sensitive personal-data requests).
  Override per session via the API's `persona`/`guardrails` fields for a
  domain-specific deployment (e.g. the banking-assistant guardrails used while
  testing kcw_agent's escalation paths).
- **Tools are opt-in and off by default** - pass `tools`/`tool_executor` through to
  get the same tool-calling behavior kcw_agent's orchestrator supports; a plain
  chatbot session runs with none.

## HTTP API (`kcw_chatbot/backend/api.py`, FastAPI)

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/sessions` | `{ persona?, guardrails?, model?, judge_model? }` (all optional) | `{ session_id }` |
| `POST` | `/sessions/{session_id}/messages` | `{ message }` | `{ text, source, tags }` |
| `GET` | `/sessions/{session_id}/history` | - | `[{ role, content }, ...]` |
| `DELETE` | `/sessions/{session_id}` | - | `{ status }` |
| `GET` | `/health` | - | `{ status }` |

- **Sessions are in-process, in-memory** (`dict[str, Chatbot]`) - they don't
  survive a process restart and don't scale past one backend process. Fine for a
  prototype; swapping in a real session store (Redis, a DB) later doesn't change
  the API shape.
- **Per-session locking.** `Chatbot.send` mutates the session's history and
  `Orchestrator.run` is a fully blocking call (see kcw_agent's README on
  synchronous behavior) - two concurrent requests for the *same* session are
  serialized with a per-session `threading.Lock` so they can't interleave and
  corrupt history. Requests for *different* sessions still run concurrently
  (FastAPI's threadpool), since each session's lock is independent.

Run it:

```bash
pip install -e ./kcw_agent -e ./kcw_chatbot
python -m kcw_chatbot          # serves on 127.0.0.1:8000 by default
```

`GENAI_API_HOST`/`GENAI_API_KEY`/`KCW_AGENT_CACHE_DB` are **required** - `api.py`
reads them once at import time and fails fast (`KeyError`) on startup if any is
missing, rather than letting a session construct with a silently missing
credential. `KCW_CHATBOT_HOST`/`KCW_CHATBOT_PORT` override the bind address.
`KCW_CHATBOT_MODEL`/`KCW_CHATBOT_JUDGE_MODEL` override the default models used
when a session doesn't specify its own. `KCW_CHATBOT_AGENT_ID` overrides the
`agent_id` tagged on this deployment's trace spans (default `"kcw_chatbot"`).

## Frontend (`kcw_chatbot/frontend/`)

A React + Vite + TypeScript + Tailwind single-page app - a plain chat window
(message bubbles, auto-growing input, "New chat") built mobile-first
(`viewport-fit=cover` + `env(safe-area-inset-*)`, `100dvh` layout). It talks only
to the HTTP API above via `fetch` - it never reads `GENAI_API_HOST`/
`GENAI_API_KEY`/`KCW_AGENT_CACHE_DB` itself; the backend owns that composition
root. Assistant replies are shown with a small badge for `source`/`tags` so you
can see cache hits vs. full reasoning vs. escalation while testing.

Run it (with the backend already running on `:8000`):

```bash
cd kcw_chatbot/frontend
npm install
npm run dev     # serves on :5173, reachable from other devices on the LAN too
```

Set `VITE_API_BASE_URL` (e.g. in `kcw_chatbot/frontend/.env.local`) if the
backend isn't at the default `http://127.0.0.1:8000`. The backend's
`CORSMiddleware` (in `api.py`) explicitly allows `localhost:5173`/
`127.0.0.1:5173` as origins - update it if you serve the frontend from
somewhere else.

## Not yet built

- **Persistent/shared session storage.** Sessions are process-local memory only.
