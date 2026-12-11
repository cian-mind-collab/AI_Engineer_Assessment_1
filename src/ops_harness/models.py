"""Core domain models, state enums, and Pydantic schemas for the Agent Harness."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a prefixed short UUID identifier."""
    return f"{prefix}_{uuid4().hex[:12]}"


class RunStatus(str, Enum):
    """Lifecycle states of an agent execution run."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED_LIMIT = "stopped_limit"


class ApprovalStatus(str, Enum):
    """Lifecycle states of a human-in-the-loop approval request."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class Severity(str, Enum):
    """Standard operational incident severity levels."""

    SEV1 = "SEV1"
    SEV2 = "SEV2"
    SEV3 = "SEV3"
    SEV4 = "SEV4"


class ToolCallSpec(BaseModel):
    """A single tool invocation requested by the LLM."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(..., min_length=1, max_length=100)
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMDecision(BaseModel):
    """Structured decision parsed from an LLM turn."""

    model_config = ConfigDict(extra="forbid")

    thought: str = Field(default="", description="Brief reasoning for this step.")
    action: Literal["tool_call", "final_answer"]
    tool_call: ToolCallSpec | None = None
    final_answer: str | None = None


class AgentMessage(BaseModel):
    """A message in the agent's conversation and tool history."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    step: int = 0
    tool_name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class ToolExecutionRecord(BaseModel):
    """Audit record of a tool invocation attempt and outcome."""

    id: str = Field(default_factory=lambda: new_id("tc"))
    run_id: str
    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal[
        "success",
        "validation_error",
        "timeout",
        "error",
        "awaiting_approval",
        "rejected",
    ]
    attempts: int = 1
    duration_ms: float = 0.0
    output: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ApprovalRequest(BaseModel):
    """Pending or resolved human-in-the-loop approval for a sensitive tool call."""

    id: str = Field(default_factory=lambda: new_id("apr"))
    run_id: str
    step: int
    tool_name: str
    arguments: dict[str, Any]
    rationale: str = ""
    status: ApprovalStatus = ApprovalStatus.PENDING
    decision_by: str | None = None
    decision_comment: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    decided_at: datetime | None = None


class TraceEvent(BaseModel):
    """Structured observability event emitted during an agent run."""

    id: str = Field(default_factory=lambda: new_id("evt"))
    trace_id: str
    run_id: str
    step: int
    event_type: str
    duration_ms: float | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)


class IncidentRecord(BaseModel):
    """Mock external incident created via create_incident."""

    incident_id: str
    title: str
    description: str
    severity: Severity
    status: str = "OPEN"
    created_at: datetime = Field(default_factory=utc_now)


class AgentRun(BaseModel):
    """Complete persisted state of an operations assistant run."""

    run_id: str = Field(default_factory=lambda: new_id("run"))
    trace_id: str = Field(default_factory=lambda: new_id("trc"))
    objective: str
    status: RunStatus = RunStatus.PENDING
    step_count: int = 0
    max_steps: int = 8
    max_duration_seconds: float = 60.0
    elapsed_seconds: float = 0.0
    consecutive_malformed: int = 0
    final_answer: str | None = None
    error_message: str | None = None
    pending_approval_id: str | None = None
    messages: list[AgentMessage] = Field(default_factory=list)
    tool_calls: list[ToolExecutionRecord] = Field(default_factory=list)
    approvals: list[ApprovalRequest] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
