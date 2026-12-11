"""Structured execution tracing (JSONL log files + SQLite trace table + logger)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ops_harness.models import TraceEvent
from ops_harness.storage import StateStore

logger = logging.getLogger("ops_harness.trace")


class ExecutionTracer:
    """Records structured trace events to SQLite, JSONL files, and Python logging."""

    def __init__(self, store: StateStore, trace_dir: Path | str) -> None:
        self.store = store
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    def emit(
        self,
        *,
        trace_id: str,
        run_id: str,
        step: int,
        event_type: str,
        payload: dict[str, Any] | None = None,
        duration_ms: float | None = None,
    ) -> TraceEvent:
        event = TraceEvent(
            trace_id=trace_id,
            run_id=run_id,
            step=step,
            event_type=event_type,
            duration_ms=round(duration_ms, 2) if duration_ms is not None else None,
            payload=payload or {},
        )
        self.store.add_trace_event(event)
        self._append_jsonl(event)
        logger.info(
            "[%s] run=%s step=%d event=%s duration_ms=%s payload=%s",
            event.trace_id,
            event.run_id,
            event.step,
            event.event_type,
            event.duration_ms,
            event.payload,
        )
        return event

    def _append_jsonl(self, event: TraceEvent) -> None:
        trace_file = self.trace_dir / f"{event.run_id}.jsonl"
        with trace_file.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")

    def trace_file_path(self, run_id: str) -> Path:
        return self.trace_dir / f"{run_id}.jsonl"
