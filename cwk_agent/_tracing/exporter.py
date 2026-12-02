from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult


class SqliteSpanExporter(SpanExporter):
    """Writes finished spans to a local SQLite file - no network involved,
    and plain-SQL-queryable for a future dashboard. Mirrors the same
    local-file pattern `_cache/store.py`'s `SqliteStore` already uses.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spans (
                    trace_id TEXT NOT NULL,
                    span_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    name TEXT NOT NULL,
                    start_time_ns INTEGER NOT NULL,
                    end_time_ns INTEGER NOT NULL,
                    status_code TEXT NOT NULL,
                    status_message TEXT,
                    attributes TEXT NOT NULL,
                    events TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_spans_trace_id ON spans(trace_id)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            with self._connect() as conn:
                for span in spans:
                    ctx = span.get_span_context()
                    parent = span.parent
                    conn.execute(
                        """
                        INSERT INTO spans
                            (trace_id, span_id, parent_span_id, name, start_time_ns,
                             end_time_ns, status_code, status_message, attributes, events)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            format(ctx.trace_id, "032x"),
                            format(ctx.span_id, "016x"),
                            format(parent.span_id, "016x") if parent else None,
                            span.name,
                            span.start_time,
                            span.end_time,
                            span.status.status_code.name,
                            span.status.description,
                            json.dumps(dict(span.attributes or {}), default=str),
                            json.dumps(
                                [
                                    {
                                        "name": e.name,
                                        "timestamp": e.timestamp,
                                        "attributes": dict(e.attributes or {}),
                                    }
                                    for e in span.events
                                ],
                                default=str,
                            ),
                        ),
                    )
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        pass
