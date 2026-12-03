# kcw_agentic_tools

Generic, reusable tool implementations for agents built on `kcw_agent`.

## Why this package exists, separate from `kcw_agent` and from any one agent

- **`kcw_agent` is a harness, not a tool provider.** It defines the `ToolSpec`/executor *shape*
  `OrchestratorConfig.tools`/`tool_executor` expect and runs whichever tools it's handed - but it
  ships none itself. Which tools exist, what they're allowed to touch, and how aggressively to
  constrain them are product decisions, not harness infrastructure.
- **A capability like "browse the public web" isn't specific to any one agent.** If every agent that
  wants it reimplements its own SSRF-safe fetch logic, every agent either duplicates the hardening
  work or reinvents it worse (or skips it). This package exists so that work happens once.
- **Agent-specific tools still don't belong here.** A tool that only makes sense for one agent's
  domain (e.g. a banking agent's "look up this account's balance") belongs inside that agent, not in
  this package. `kcw_agentic_tools` is only for capabilities generic enough to be shared across
  multiple, unrelated agents.

## Usage

```python
from kcw_agent import OrchestratorConfig
from kcw_agentic_tools import WEB_SEARCH_TOOL, WEB_FETCH_TOOL, make_web_tool_executor

config = OrchestratorConfig(
    ...,
    tools=[WEB_SEARCH_TOOL, WEB_FETCH_TOOL],
    tool_executor=make_web_tool_executor(),
)
```

Any caller enabling a tool from this package should harden its own guardrails accordingly - tool
results (and anything a tool fetches) are attacker-reachable input. See `kcw_chatbot`'s `Chatbot` for
the pattern: append a tool-use guardrail addendum to `guardrails` whenever `tools` is non-empty,
generic to whichever tools are enabled.

## `web_search` / `web_fetch` (`kcw_agentic_tools/_web.py`)

- `web_search(query, max_results=5)` - a short, source-attributed digest from
  [`ddgs`](https://github.com/deedy5/ddgs), a third-party metasearch library - a real
  general-purpose web search (not a knowledge-panel/encyclopedia lookup), so it can surface
  current/live information (weather, prices, scores, news, ...) as well as reference facts.
  No account or API key required.

  **Explicit tradeoff**: `ddgs` works by querying search-engine backends in a way those engines
  don't officially document or support as an API - the same risk category as scraping a rendered
  results page (no SLA, could break without notice if a backend changes its anti-bot defenses).
  This was the deliberate choice after two alternatives were tried and both failed in practice:
  (1) a documented, keyed API (e.g. Tavily/Brave) - ruled out because no account/API key was
  available; (2) free public SearXNG instances (also no account needed) - tested against ~20
  instances from this project's dev environment and every one failed (rate-limited or
  bot-challenge-walled). If a documented API key becomes available later, swapping `_ddgs_search`
  for a keyed API call in `_web.py` is a contained change - nothing about `WEB_SEARCH_TOOL`'s
  interface or `web_search`'s return shape needs to change.
- `web_fetch(url)` - the text content of one specific public page, truncated to a safe length.
  Use this after `web_search` to pull the actual current value off a promising result page (a
  search snippet alone is rarely the live number itself).

**Security model for `web_fetch`** (and for following `web_search`'s result URLs manually) - this is
the one place in `kcw_agentic_tools` that makes outbound network calls to addresses the *model*
chooses, so it's deliberately conservative:

- Only `http`/`https` on the default ports (80/443) - no `file://`, no `data:`, no arbitrary ports
  (this also blocks the tool from being used to scan other services on the host, including a caller's
  own API port).
- Every hostname is resolved and *every* resolved address is checked against private/loopback/
  link-local/reserved/multicast ranges (and their IPv4-mapped IPv6 equivalents) before connecting -
  this blocks both static private-IP targets and DNS-rebinding (a public-looking hostname that
  resolves to `127.0.0.1` or a cloud metadata address like `169.254.169.254`).
- Redirects are followed manually, with every hop re-validated against the same checks, instead of
  trusting a library's default auto-follow.
- Responses are capped in size, time, and redirect count, and only text-ish content types are
  accepted - this is read-only data retrieval; nothing fetched is ever executed, rendered, or treated
  as code.
- Every result returned to the model is wrapped in explicit `[UNTRUSTED WEB CONTENT]` markers, since
  fetched content is attacker-reachable input and a classic prompt-injection vector.
- The executor never raises - every failure (blocked address, timeout, non-text content, upstream
  error) becomes a plain string result, since `kcw_agent`'s `full_reasoning` tool loop has no
  try/except around `tool_executor` calls.
- TLS verification trusts the OS default certificate store first (so deployments behind a corporate
  TLS-inspecting proxy work, since its root CA is expected to be installed there), falling back to
  `certifi`'s bundle so public HTTPS still works in minimal environments with no system CA bundle.
  Note: on some platforms (e.g. stock macOS Python builds) the "OS default store" does not include
  certificates installed only in the system Keychain - if outbound TLS fails behind such a proxy, set
  `SSL_CERT_FILE` to a bundle that includes the proxy's CA when starting the process.

## Not yet built

- More generic tools beyond web search/fetch (this package is meant to grow as agents need more
  shared capabilities).
