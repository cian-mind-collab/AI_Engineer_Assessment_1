"""SQLite persistence layer for runs, messages, tool calls, approvals, traces, and incidents."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from ops_harness.models import (
    AgentMessage,
    AgentRun,
    ApprovalRequest,
    ApprovalStatus,
    IncidentRecord,
    RunStatus,
    Severity,
    ToolExecutionRecord,
    TraceEvent,
)


class StateStore:
    """Relational SQLite store backing agent state, audit logs, and mock incidents."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    status TEXT NOT NULL,
                    step_count INTEGER NOT NULL DEFAULT 0,
                    max_steps INTEGER NOT NULL,
                    max_duration_seconds REAL NOT NULL,
                    elapsed_seconds REAL NOT NULL DEFAULT 0.0,
                    consecutive_malformed INTEGER NOT NULL DEFAULT 0,
                    final_answer TEXT,
                    error_message TEXT,
                    pending_approval_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    step INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_name TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tool_calls (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    step INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    output_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS approvals (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    step INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    rationale TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    decision_by TEXT,
                    decision_comment TEXT,
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                );

                CREATE TABLE IF NOT EXISTS trace_events (
                    id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    step INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    duration_ms REAL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_run_id ON messages(run_id);
                CREATE INDEX IF NOT EXISTS idx_tool_calls_run_id ON tool_calls(run_id);
                CREATE INDEX IF NOT EXISTS idx_approvals_run_id ON approvals(run_id);
                CREATE INDEX IF NOT EXISTS idx_trace_events_run_id ON trace_events(run_id);
                """
            )

    def create_run(self, run: AgentRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, trace_id, objective, status, step_count, max_steps,
                    max_duration_seconds, elapsed_seconds, consecutive_malformed,
                    final_answer, error_message, pending_approval_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.trace_id,
                    run.objective,
                    run.status.value,
                    run.step_count,
                    run.max_steps,
                    run.max_duration_seconds,
                    run.elapsed_seconds,
                    run.consecutive_malformed,
                    run.final_answer,
                    run.error_message,
                    run.pending_approval_id,
                    run.created_at.isoformat(),
                    run.updated_at.isoformat(),
                ),
            )

    def update_run(self, run: AgentRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?,
                    step_count = ?,
                    elapsed_seconds = ?,
                    consecutive_malformed = ?,
                    final_answer = ?,
                    error_message = ?,
                    pending_approval_id = ?,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (
                    run.status.value,
                    run.step_count,
                    run.elapsed_seconds,
                    run.consecutive_malformed,
                    run.final_answer,
                    run.error_message,
                    run.pending_approval_id,
                    run.updated_at.isoformat(),
                    run.run_id,
                ),
            )

    def add_message(self, run_id: str, message: AgentMessage) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (run_id, step, role, content, tool_name, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    message.step,
                    message.role,
                    message.content,
                    message.tool_name,
                    json.dumps(message.metadata, default=str),
                    message.created_at.isoformat(),
                ),
            )

    def add_tool_call(self, record: ToolExecutionRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tool_calls (
                    id, run_id, step, tool_name, arguments_json, status,
                    attempts, duration_ms, output_json, error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.run_id,
                    record.step,
                    record.tool_name,
                    json.dumps(record.arguments, default=str),
                    record.status,
                    record.attempts,
                    record.duration_ms,
                    json.dumps(record.output, default=str) if record.output is not None else None,
                    record.error,
                    record.created_at.isoformat(),
                ),
            )

    def create_approval(self, approval: ApprovalRequest) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approvals (
                    id, run_id, step, tool_name, arguments_json, rationale,
                    status, decision_by, decision_comment, created_at, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    approval.id,
                    approval.run_id,
                    approval.step,
                    approval.tool_name,
                    json.dumps(approval.arguments, default=str),
                    approval.rationale,
                    approval.status.value,
                    approval.decision_by,
                    approval.decision_comment,
                    approval.created_at.isoformat(),
                    approval.decided_at.isoformat() if approval.decided_at else None,
                ),
            )

    def update_approval(self, approval: ApprovalRequest) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE approvals
                SET status = ?,
                    decision_by = ?,
                    decision_comment = ?,
                    decided_at = ?
                WHERE id = ?
                """,
                (
                    approval.status.value,
                    approval.decision_by,
                    approval.decision_comment,
                    approval.decided_at.isoformat() if approval.decided_at else None,
                    approval.id,
                ),
            )

    def add_trace_event(self, event: TraceEvent) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trace_events (
                    id, trace_id, run_id, step, event_type, duration_ms, payload_json, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.trace_id,
                    event.run_id,
                    event.step,
                    event.event_type,
                    event.duration_ms,
                    json.dumps(event.payload, default=str),
                    event.timestamp.isoformat(),
                ),
            )

    def get_run(self, run_id: str) -> AgentRun | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None

            msg_rows = conn.execute(
                "SELECT * FROM messages WHERE run_id = ? ORDER BY id ASC", (run_id,)
            ).fetchall()
            tc_rows = conn.execute(
                "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY created_at ASC", (run_id,)
            ).fetchall()
            apr_rows = conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? ORDER BY created_at ASC", (run_id,)
            ).fetchall()

        messages = [
            AgentMessage(
                role=r["role"],
                content=r["content"],
                step=r["step"],
                tool_name=r["tool_name"],
                metadata=json.loads(r["metadata_json"]),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in msg_rows
        ]
        tool_calls = [
            ToolExecutionRecord(
                id=r["id"],
                run_id=r["run_id"],
                step=r["step"],
                tool_name=r["tool_name"],
                arguments=json.loads(r["arguments_json"]),
                status=r["status"],
                attempts=r["attempts"],
                duration_ms=r["duration_ms"],
                output=json.loads(r["output_json"]) if r["output_json"] else None,
                error=r["error"],
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in tc_rows
        ]
        approvals = [
            ApprovalRequest(
                id=r["id"],
                run_id=r["run_id"],
                step=r["step"],
                tool_name=r["tool_name"],
                arguments=json.loads(r["arguments_json"]),
                rationale=r["rationale"],
                status=ApprovalStatus(r["status"]),
                decision_by=r["decision_by"],
                decision_comment=r["decision_comment"],
                created_at=datetime.fromisoformat(r["created_at"]),
                decided_at=datetime.fromisoformat(r["decided_at"]) if r["decided_at"] else None,
            )
            for r in apr_rows
        ]

        return AgentRun(
            run_id=row["run_id"],
            trace_id=row["trace_id"],
            objective=row["objective"],
            status=RunStatus(row["status"]),
            step_count=row["step_count"],
            max_steps=row["max_steps"],
            max_duration_seconds=row["max_duration_seconds"],
            elapsed_seconds=row["elapsed_seconds"],
            consecutive_malformed=row["consecutive_malformed"],
            final_answer=row["final_answer"],
            error_message=row["error_message"],
            pending_approval_id=row["pending_approval_id"],
            messages=messages,
            tool_calls=tool_calls,
            approvals=approvals,
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, trace_id, objective, status, step_count, max_steps,
                       elapsed_seconds, pending_approval_id, created_at, updated_at
                FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_trace_events(self, run_id: str) -> list[TraceEvent]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trace_events WHERE run_id = ? ORDER BY timestamp ASC",
                (run_id,),
            ).fetchall()
        return [
            TraceEvent(
                id=r["id"],
                trace_id=r["trace_id"],
                run_id=r["run_id"],
                step=r["step"],
                event_type=r["event_type"],
                duration_ms=r["duration_ms"],
                payload=json.loads(r["payload_json"]),
                timestamp=datetime.fromisoformat(r["timestamp"]),
            )
            for r in rows
        ]

    def create_incident(self, incident: IncidentRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO incidents (incident_id, title, description, severity, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    incident.incident_id,
                    incident.title,
                    incident.description,
                    incident.severity.value,
                    incident.status,
                    incident.created_at.isoformat(),
                ),
            )

    def list_incidents(self, limit: int = 50) -> list[IncidentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM incidents ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            IncidentRecord(
                incident_id=r["incident_id"],
                title=r["title"],
                description=r["description"],
                severity=Severity(r["severity"]),
                status=r["status"],
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    def next_incident_sequence(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM incidents").fetchone()
            return int(row["cnt"]) + 1
