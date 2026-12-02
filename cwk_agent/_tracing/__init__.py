from __future__ import annotations

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from .exporter import SqliteSpanExporter

_DB_PATH = os.environ.get("CWK_AGENT_TRACE_DB", "cwk_agent_traces.sqlite3")

# SimpleSpanProcessor exports synchronously on span end (no background thread,
# no buffered spans lost on process exit) - appropriate for a local debugging
# trace store rather than a high-throughput telemetry pipeline.
_provider = TracerProvider(resource=Resource.create({"service.name": "cwk_agent"}))
_provider.add_span_processor(SimpleSpanProcessor(SqliteSpanExporter(_DB_PATH)))
trace.set_tracer_provider(_provider)

tracer = trace.get_tracer("cwk_agent")

__all__ = ["tracer"]
