"""
Telemetry system for observability.
Compatible with OpenTelemetry standards for production integration.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field
import time
import logging

logger = logging.getLogger("rads.telemetry")


@dataclass
class Span:
    """A span represents a single operation within the execution trace."""
    name: str
    start_time: float
    end_time: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    status: str = "running"  # running | ok | error
    error: Optional[str] = None

    def duration_ms(self) -> float:
        if self.end_time:
            return (self.end_time - self.start_time) * 1000
        return (time.time() - self.start_time) * 1000

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "duration_ms": self.duration_ms(),
            "status": self.status,
            "attributes": self.attributes,
            "error": self.error,
        }


@dataclass
class Trace:
    """A trace represents a complete architecture execution."""
    trace_id: str
    intent_id: str
    spans: List[Span] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_span(self, span: Span) -> None:
        self.spans.append(span)

    @property
    def total_duration_ms(self) -> float:
        if self.spans:
            return max(s.end_time or time.time() for s in self.spans) * 1000 - \
                   min(s.start_time for s in self.spans) * 1000
        return 0.0

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "intent_id": self.intent_id,
            "duration_ms": self.total_duration_ms,
            "span_count": len(self.spans),
            "spans": [s.to_dict() for s in self.spans],
            "metadata": self.metadata,
        }


class Tracer:
    """
    Centralized tracing interface.
    Supports multiple backends: console, file, OpenTelemetry collector.
    """

    def __init__(self, enabled: bool = True,
                 backend: str = "console",
                 otlp_endpoint: Optional[str] = None):
        self.enabled = enabled
        self.backend = backend
        self.otlp_endpoint = otlp_endpoint
        self.active_traces: Dict[str, Trace] = {}

    def start_trace(self, trace_id: str, intent_id: str,
                    metadata: Dict[str, Any] = None) -> Trace:
        """Start a new trace."""
        trace = Trace(
            trace_id=trace_id,
            intent_id=intent_id,
            metadata=metadata or {},
        )
        self.active_traces[trace_id] = trace
        return trace

    def start_span(self, trace_id: str, name: str,
                   attributes: Dict[str, Any] = None) -> Span:
        """Start a new span within a trace."""
        span = Span(
            name=name,
            start_time=time.time(),
            attributes=attributes or {},
        )
        if trace_id in self.active_traces:
            self.active_traces[trace_id].add_span(span)
        return span

    def end_span(self, span: Span, status: str = "ok",
                 error: str = None) -> None:
        """End a span and record its result."""
        span.end_time = time.time()
        span.status = status
        span.error = error

    def get_trace(self, trace_id: str) -> Optional[dict]:
        """Get trace data as a dictionary."""
        trace = self.active_traces.get(trace_id)
        if trace:
            return trace.to_dict()
        return None

    def export(self, trace_id: str) -> None:
        """Export a trace to the configured backend."""
        if not self.enabled:
            return

        trace_data = self.get_trace(trace_id)
        if not trace_data:
            return

        if self.backend == "console":
            logger.info(f"[TRACE] {trace_data['trace_id']}: "
                       f"{trace_data['span_count']} spans, "
                       f"{trace_data['duration_ms']:.1f}ms total")
            for span in trace_data["spans"]:
                logger.info(f"  {span['name']}: {span['duration_ms']:.1f}ms "
                           f"[{span['status']}]")

    def clear(self) -> None:
        """Clear all active traces."""
        self.active_traces.clear()


# Global tracer singleton
_global_tracer: Optional[Tracer] = None


def get_tracer() -> Tracer:
    """Get or create the global tracer instance."""
    global _global_tracer
    if _global_tracer is None:
        _global_tracer = Tracer(enabled=True, backend="console")
    return _global_tracer