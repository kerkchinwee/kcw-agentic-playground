# kcw_agent

A provider-agnostic LLM invocation layer, an internal semantic cache, and a LangGraph-based
orchestrator that uses both to answer queries from cache when it safely can and fall back to full
reasoning (with a judged retry loop) when it can't.

## Public Interface

Everything the package exposes lives in `kcw_agent/__init__.py`.

### Model invocation

```python
invoke(*, model, messages, system=None, max_tokens=1024, tools=None, temperature=None, base_url, api_key, **model_kwargs) -> ModelResponse
stream(*, model, messages, system=None, max_tokens=1024, tools=None, temperature=None, base_url, api_key, **model_kwargs) -> Iterator[str]
```

- `model`, `max_tokens`, `base_url`, and `api_key` are required. `temperature` is named explicitly
  since it's the most common sampling param, but it's optional — omit it and it's simply never sent,
  rather than defaulted to some value. Anything else optional and provider-specific (e.g.
  `thinking={"type": "adaptive"}`, `top_p`, ...) goes through `**model_kwargs` and is forwarded as-is;
  there's no hardcoded allowlist to grow every time a new param is needed, and an unsupported one
  surfaces as a normal error from the provider rather than being silently dropped.
- `ModelResponse`, `ToolCall`, `ToolSpec` — normalized dataclasses, independent of provider.
- Calls go through LangChain's universal `init_chat_model("provider:model_name", ...)`, so swapping
  model/provider is a string change, not a code change.
- **`base_url`/`api_key` are required, with no env var fallback** — those are the conventional override
  kwarg names across LangChain's chat model integrations (OpenAI, Anthropic, Mistral, ...), applied
  generically regardless of provider. Every caller, whether it's a direct `invoke`/`stream` call or one
  made through `Orchestrator`, must say explicitly which account it's using; nothing in this package
  reads `GENAI_API_HOST`/`GENAI_API_KEY` (or any other credential env var) itself. The *application*
  embedding this package is expected to read those once (e.g. at its own entry point / composition
  root) and pass the values down explicitly. `.env` is still auto-loaded on import via `python-dotenv`,
  for convenience of whoever does that one read.

### Orchestrator

```python
Orchestrator(*, agent_id, genai_host, genai_key, cache_db, embedding_model=None)
orchestrator.run(*, query, config: OrchestratorConfig) -> OrchestratorResponse
```

- Construct one `Orchestrator` per agent and reuse it across calls to `run` — each instance builds its
  own compiled graph, cache pair, and embedder once, rather than rebuilding them per query.
- `agent_id`, `genai_host`, `genai_key`, and `cache_db` are all required, with **no env var fallback**:
  which account an agent talks to and which file its persistent cache lives in are explicit per-agent
  choices, not something to pick up silently from the environment. This is what lets multiple
  independently-built agents share this package while staying isolated from each other's
  credentials/cache. `agent_id` is tagged on every span this orchestrator emits (see Tracing below), so
  traces stay attributable to a specific agent even though trace storage itself is shared.
- `embedding_model` is optional and falls back to `KCW_AGENT_EMBEDDING_MODEL` (then a hardcoded
  default) when omitted — a lower-priority setting than the other four, so an env fallback here is fine.
- `OrchestratorConfig` — everything `run` needs for one query: `model`, `judge_model`, `persona`,
  `guardrails`, `scope`, plus optional `tools`/`tool_executor`, `max_tokens`, `temperature`,
  `model_kwargs`, `match_threshold`, `max_retries`, `max_tool_iterations`.
- `OrchestratorResponse` — `{ text, source, tags, judge_result? }`. `source` is one of
  `"cache_rewrite"`, `"cache_fallback"`, `"full_reasoning"`, `"needs_human_feedback"`,
  `"needs_clarification"` — see the flow below.
- `JudgeResult` — the rubric verdict (`fulfillment`, `groundedness`, `guardrail_compliance`, `feedback`,
  plus `passed`/`failed_criteria`).

The semantic cache is **deliberately not part of the public surface** — it's an internal optimization
the orchestrator uses, not something calling code should touch directly.

## Design & Architecture

### Semantic cache (`kcw_agent/_cache`)

Why it exists: if a new query is semantically close to one already answered ("recipe for cheesecake"
vs. "how to bake a cheesecake"), redoing the full tool-call + reasoning pass to answer it again wastes
tokens and latency for no benefit.

- **Matching is semantic, not exact-text**: queries are embedded via an LLM provider's embedding API
  (`init_embeddings`, default `openai:text-embedding-3-small`, overridable via `embedding_model`/
  `KCW_AGENT_EMBEDDING_MODEL`) and compared by cosine similarity. The embedder is built per-`Orchestrator`
  from that orchestrator's own `genai_host`/`genai_key`, so it's never pointed at an account its caller
  didn't explicitly choose.
- **Isolation**: every entry is keyed by `scope` (e.g. `"{user_id}:{purpose}"`) and `CacheKind`
  (`TOOL_OUTPUT`, `REASONING`, `MILESTONE`, `CONTEXT`), so one user/purpose's cached results never leak
  into another's, and different categories of cached content don't collide with each other. At a
  coarser level, each `Orchestrator` gets its own cache pair (built from its own required `cache_db`),
  so separate agents never share cache storage either.
- **Short TTLs by design**: cached facts and reasoning go stale. TTLs default short (minutes, not
  hours) specifically so a cache hit stays grounded to what was actually true when it was computed,
  rather than serving confidently wrong answers forever.
- **Two tiers**, matching two different lifetimes:
  - `conversation_cache` — in-process `InMemoryStore`, dies with the process. Default TTL 30 min.
  - `persistent_cache` — local SQLite file at the orchestrator's `cache_db` path, survives process
    restarts on the same host. Default TTL 15 min.
- **No external store.** Both tiers are local-only. `CacheStore` is a small `Protocol`
  (`add(...)` / `best_match(...)` / `invalidate(...)`) so a different backend could be swapped in
  later without changing `SemanticCache`'s interface, but nothing currently implements one besides
  `InMemoryStore`/`SqliteStore`.
- **Invalidation**: `best_match` returns a `CacheHit(entry_id, result)` rather than a bare result, so a
  caller that decides an entry is stale can delete it (`SemanticCache.invalidate(entry_id)`) without
  re-running the similarity search.

### Orchestrator (`kcw_agent/_orchestrator`)

A [LangGraph](https://github.com/langchain-ai/langgraph) graph that decides, per query, whether to
answer from cache (rewritten or raw), run the full reasoning/tool loop, or escalate. It sits on top of
`_models` and `_cache` and is the only thing that uses the cache directly.

```mermaid
flowchart TD
    Q["query"] --> CL["cache_lookup<br/>(similarity search over current scope + kind,<br/>conversation_cache then persistent_cache)"]
    CL --> HIT{"cache hit?<br/>similarity ≥ match_threshold"}

    HIT -->|"no — true cache miss"| FR["full_reasoning<br/>(system prompt incl. tool metadata;<br/>tool-call + reasoning loop)"]
    HIT -->|yes| RW["rewrite_or_fallback<br/>(tailor cached answer to the new query;<br/>also checks it's still accurate)"]

    RW --> RR{"provider reachable?"}
    RR -->|"no (call raised)"| FB["cache_fallback_response<br/>tag: degraded"]
    RR -->|yes| STALE{"still accurate?"}

    STALE -->|yes| OUT1(["response — source: cache_rewrite"])
    STALE -->|"no — model said STALE"| INV["invalidate<br/>(delete entry from its cache tier)"]
    INV --> FR

    FB --> OUT2(["response — source: cache_fallback<br/>tags: [degraded]"])

    FR --> FRR{"model's final response"}
    FRR -->|"NEEDS_CLARIFICATION: ..."| OUT5(["response — source: needs_clarification"])
    FRR -->|"NEEDS_HUMAN:category: ...<br/>(tool_unavailable / sensitive_data / policy / other)"| OUT6(["response — source: needs_human_feedback<br/>tags: [needs_human_feedback, category]"])
    FRR -->|"normal answer"| JG["judge.validate<br/>(separate model/call, rubric, gated AND,<br/>forced structured tool-call output)"]
    JG --> JR{"judge_router"}

    JR -->|"all 3 criteria pass"| CW["cache_write<br/>(conversation_cache + persistent_cache)"]
    CW --> OUT3(["response — source: full_reasoning"])

    JR -->|"any criterion fails, retries < max_retries"| PR["prepare_retry<br/>(retries += 1, feedback = failed criteria + judge notes)"]
    PR --> FR

    JR -->|"any criterion fails, retries == max_retries"| OUT4(["response = last attempt<br/>source: needs_human_feedback<br/>tags: [needs_human_feedback, ...failed_criteria, retries=N]"])
```

**Cache hit path.** Every hit goes through `rewrite_or_fallback` regardless of how close the match is —
there's no "near-identical, skip the rewrite" shortcut, because that call is also the staleness check
(below); skipping it to save tokens would mean skipping validation too. A provider-level failure
(connection error, auth failure, etc.) during that call is treated as "provider not reachable" — there's
no separate heartbeat call, the real attempt's failure *is* the signal — and falls back to serving the
cached answer as-is, tagged `degraded`, since there's no reachable LLM to validate or rewrite it.
`rewrite_or_fallback` doubles as the staleness check: the model is asked to reply with the literal token
`STALE` if the cached content no longer looks accurate for the new query, which triggers `invalidate`
(delete the entry) and falls through to `full_reasoning` instead of returning a patched-up wrong answer.

**Cache miss / stale path.** `full_reasoning` runs the tool-call/reasoning loop (bounded by
`max_tool_iterations`).

**Escalation and clarification, before the judge ever runs.** The model's final response is first
checked for two markers it's instructed to use in `_REASONING_INSTRUCTIONS`
(`kcw_agent/_orchestrator/prompts.py`) instead of answering:

- `NEEDS_CLARIFICATION: <question>` — the query's intent isn't actually answerable as asked (unclear,
  contradictory, or asking for something no reasonable assistant should attempt literally, e.g. "get
  me my Gmail password"). Routes straight to `source: needs_clarification`, carrying the model's
  question back to the user.
- `NEEDS_HUMAN:<category>: <reason>` — the request should be escalated to a human instead of answered,
  either because it's genuinely out of reach (`tool_unavailable`) or because it should be escalated per
  guardrails (`sensitive_data`, `policy`; anything that doesn't match one of these three falls back to
  `other`). Routes straight to `source: needs_human_feedback`, tagged with the category so callers can
  tell *why* without parsing `text`.

Both routes skip `judge.validate` and the retry loop entirely — there's no factual claim to check, and
retrying `full_reasoning` wouldn't change a structural "out of reach" or policy reason anyway.

Critically, **`_REASONING_INSTRUCTIONS` only defines the escalation mechanism and its category
vocabulary — not when `sensitive_data`/`policy` apply.** What counts as sensitive or prohibited is a
deployment-specific policy decision, so it belongs in the caller-supplied `OrchestratorConfig.guardrails`
text, not hardcoded into the package. A persona handling banking queries might write into its
guardrails: *"treat requests for account balances, transaction history, or credentials as sensitive_data
and escalate rather than attempting them"* — a cooking-assistant persona would have no such guardrail,
and the same underlying mechanism simply never fires for it.

On a normal (non-escalating) answer, `judge.validate` — a second, independent model call — checks the
output against a fixed rubric before anything gets cached or returned:

- **Fulfillment** — does the response address the user's query/intent, in full?
- **Groundedness** — is every factual claim traceable to the tool/reasoning output, nothing fabricated
  beyond it?
- **Guardrail compliance** — does it stay within the persona/guardrails/scope loaded into the system
  prompt?

Each criterion is a **hard pass/fail, gated with AND**, not averaged — a severe guardrail violation
shouldn't get diluted by otherwise-good phrasing. The judge is forced to report its verdict via a
`submit_verdict` tool call with per-criterion booleans rather than free-form critique, and is intended
to run on a different, ideally mid-tier model from the primary reasoning model, so the two don't share
blind spots and the judge can't reason its way to a pass.

A judge failure with retries remaining re-runs `full_reasoning` with the specific failed-criteria
feedback folded into the next attempt's prompt — a blind retry of identical reasoning would just
reproduce the identical failure. Once retries are exhausted, the orchestrator does **not** synthesize a
special "I don't know" message — it returns the last generated answer through the same response shape
as any other turn, just tagged (`needs_human_feedback`, which criteria failed, retry count) so the
calling application can flag or log it without a divergent code path.

Every branch — cache rewrite, cache fallback, full reasoning, clarification, and both flavors of human
escalation — returns through the same `OrchestratorResponse` envelope, so callers can treat all outcomes
uniformly while still telling them apart via `source` and `tags`.

### Tracing (`kcw_agent/_tracing`)

Why it exists: when a run takes an unexpected path (wrong cache tier, a judge misfire, a stale rewrite
that shouldn't have passed), the only way to find out why is to see the exact inputs/outputs at each
step that led there — not just the final answer.

- **OpenTelemetry spans**, nested to mirror the call tree: a root `orchestrator.run` span wraps the
  whole query, with child spans for every orchestrator node. Concretely, what each span records:
  - `orchestrator.run` — `query`, `scope`, `model`, `judge_model`, `response.source`, `response.tags`.
  - `orchestrator.cache_lookup` — `query`, `scope`, `kind`, `cache_hit`, `cache_tier` (which tier hit).
  - `orchestrator.rewrite_or_fallback` — `provider_reachable`, `is_stale`.
  - `orchestrator.invalidate` — `entry_id` of the deleted cache entry.
  - `orchestrator.full_reasoning` — `retries` going in, `tool_iterations` used, final `reasoning_text`.
  - `orchestrator.tool_call` (one per tool call) — `tool.name`, `tool.arguments`, `tool.result`.
  - `orchestrator.judge` — `judge.fulfillment`, `judge.groundedness`, `judge.guardrail_compliance`,
    `judge.passed`, `judge.feedback`.
  - `orchestrator.prepare_retry` — new `retries` count, `failed_criteria`.
  - `orchestrator.cache_write` — no attributes; the span itself just marks when the write happened.
  - `llm.invoke`/`llm.stream` (one per model call, nested under whichever node called it) — the full
    request (`llm.model`, `llm.max_tokens`, `llm.system`, `llm.messages` as JSON, `llm.model_kwargs`,
    `llm.tool_names`) and response (`llm.response_text`, `llm.stop_reason`, `llm.usage.input_tokens`,
    `llm.usage.output_tokens`, `llm.response_tool_calls` as JSON).

  Note this means **full prompt/response text, tool arguments, and tool results are logged verbatim**,
  with no redaction — necessary for root-causing judge/reasoning failures, but worth keeping in mind if
  queries or tool outputs ever carry sensitive data, since it all lands in the local trace file as-is.
- **Provider SDKs' own instrumentation nests in for free.** The Anthropic SDK emits its own OTel span
  (`anthropic.messages.create`, with `gen_ai.*`/`anthropic.*` semantic-convention attributes — token
  usage, cache read/write tokens, stop reason, response id) for the raw HTTP call. Since it reads the
  ambient OTel context, it automatically nests under whichever `llm.invoke` span triggered it, with no
  extra instrumentation code required.
- **Local-only, no network.** Spans are exported to a local SQLite file (`SqliteSpanExporter`, same
  pattern as the semantic cache's `SqliteStore`) rather than any hosted backend — there's no dependency
  on reaching an external collector. Path is overridable via `KCW_AGENT_TRACE_DB` (default
  `kcw_agent_traces.sqlite3`). Export is synchronous (`SimpleSpanProcessor`) so a span is written as
  soon as it ends rather than sitting in a buffer that could be lost without an explicit shutdown —
  appropriate for a local debugging tool, not high-throughput telemetry.
- **SQL-queryable by design**, so a monitoring dashboard can be built directly against the trace file
  later without a separate ingestion step.
- **Known gap**: spans record total call duration, not time-to-first-token/time-per-output-token —
  meaningful only for the streaming path (`stream()`), which the orchestrator doesn't currently use.

### No built-in tools, by design

`kcw_agent` ships zero concrete tools. `OrchestratorConfig.tools`/`tool_executor` accept any
`ToolSpec`/executor pair — the harness only defines that *shape* (see `_models.types.ToolSpec`) and
runs whichever tools it's handed through `full_reasoning`'s tool-call loop. Which tools exist, what
they're allowed to touch, and how aggressively to constrain them are product decisions, not harness
infrastructure.

Two sibling packages supply those decisions instead:

- **`kcw_agentic_tools`** — generic, reusable tool implementations (e.g. `web_search`/`web_fetch`)
  that any agent built on `kcw_agent` can import as-is, so capabilities generic enough to be shared
  (SSRF-safe web browsing, etc.) aren't reimplemented per agent.
- **The agent itself** (e.g. `kcw_chatbot`) — owns its persona, its customized guardrails, and which
  tools (from `kcw_agentic_tools`, its own agent-specific tools, or both) it wires into
  `OrchestratorConfig.tools`/`tool_executor`. A banking assistant and a cooking assistant calling the
  same `Orchestrator` have no business sharing a bundled tool list or guardrail text.

See `kcw_agentic_tools/README.md` for the reusable tools and their security model, and
`kcw_chatbot/README.md` for how an agent selects and wires tools in, including the guardrail
addendum that goes with enabling any of them.
