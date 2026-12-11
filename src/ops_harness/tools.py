"""Mock operations tools, Pydantic I/O validation schemas, and ToolRegistry."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ops_harness.models import IncidentRecord, Severity
from ops_harness.storage import StateStore


class ToolError(Exception):
    """Base exception for tool execution errors."""


class ToolTransientError(ToolError):
    """Retryable transient error (e.g., temporary upstream 503 or network blip)."""


class ToolFatalError(ToolError):
    """Non-retryable tool error (e.g., unknown resource or invalid state)."""


class ToolInputValidationError(ToolError):
    """Raised when tool arguments fail Pydantic schema validation."""


class ToolOutputValidationError(ToolError):
    """Raised when a tool returns data violating its output schema."""


# --- Input & Output Schemas ---


class SearchKnowledgeBaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=200, description="Search keywords or topic.")

    @field_validator("query")
    @classmethod
    def strip_and_check_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("query must contain at least 2 non-whitespace characters")
        return cleaned


class KnowledgeBaseDocument(BaseModel):
    doc_id: str
    title: str
    category: str
    service: str
    tags: list[str]
    updated_at: str
    content: str
    relevance_score: float = Field(..., ge=0.0)


class SearchKnowledgeBaseOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    total_matches: int = Field(..., ge=0)
    documents: list[KnowledgeBaseDocument]


class GetServiceStatusInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_name: str = Field(
        ...,
        min_length=2,
        max_length=80,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Canonical service identifier (e.g. payments-api, auth-service).",
    )


class GetServiceStatusOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_name: str
    status: Literal["healthy", "degraded", "outage"]
    region: str
    owner_team: str
    uptime_percent: float = Field(..., ge=0.0, le=100.0)
    p99_latency_ms: int = Field(..., ge=0)
    error_rate_percent: float = Field(..., ge=0.0, le=100.0)
    active_alerts: list[str]
    last_checked: str


class CreateIncidentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=5, max_length=160, description="Concise incident summary.")
    description: str = Field(
        ..., min_length=10, max_length=2000, description="Detailed impact, symptoms, and runbook notes."
    )
    severity: Severity = Field(..., description="Incident severity: SEV1, SEV2, SEV3, or SEV4.")


class CreateIncidentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(..., pattern=r"^INC-\d{4}-\d{4}$")
    title: str
    description: str
    severity: Severity
    status: Literal["OPEN"]
    created_at: str


# --- Tool Specification & Registry ---


ToolHandler = Callable[[BaseModel], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for a tool registered in the harness."""

    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: ToolHandler
    requires_approval: bool = False
    retryable: bool = True
    timeout_seconds: float | None = None

    def json_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "requires_approval": self.requires_approval,
            "retryable": self.retryable,
            "parameters": self.input_model.model_json_schema(),
        }


class ToolRegistry:
    """Registry that manages tool specs and enforces input/output validation."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def export_schemas(self) -> list[dict[str, Any]]:
        return [spec.json_schema() for spec in self._tools.values()]

    def validate_input(self, tool_name: str, raw_args: dict[str, Any]) -> BaseModel:
        spec = self._tools.get(tool_name)
        if spec is None:
            raise ToolFatalError(f"Unknown tool: '{tool_name}'")
        if not isinstance(raw_args, dict):
            raise ToolInputValidationError(
                f"Arguments for '{tool_name}' must be a JSON object, got {type(raw_args).__name__}."
            )
        try:
            return spec.input_model.model_validate(raw_args)
        except ValidationError as exc:
            raise ToolInputValidationError(
                f"Input validation failed for '{tool_name}': {exc}"
            ) from exc

    def validate_output(self, tool_name: str, raw_output: Any) -> dict[str, Any]:
        spec = self._tools.get(tool_name)
        if spec is None:
            raise ToolFatalError(f"Unknown tool: '{tool_name}'")
        try:
            validated = spec.output_model.model_validate(raw_output)
        except ValidationError as exc:
            raise ToolOutputValidationError(
                f"Output validation failed for '{tool_name}': {exc}"
            ) from exc
        return validated.model_dump(mode="json")


# --- Default Mock Tool Factory ---


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def build_default_tool_registry(
    *,
    store: StateStore,
    kb_path: Path | str,
    services_path: Path | str,
) -> ToolRegistry:
    """Build the default ToolRegistry with the three required mock operations tools."""
    kb_file = Path(kb_path)
    svc_file = Path(services_path)

    with kb_file.open("r", encoding="utf-8") as fh:
        kb_docs: list[dict[str, Any]] = json.load(fh)

    with svc_file.open("r", encoding="utf-8") as fh:
        services_data: dict[str, dict[str, Any]] = json.load(fh)

    async def search_knowledge_base(args: BaseModel) -> dict[str, Any]:
        assert isinstance(args, SearchKnowledgeBaseInput)
        query_tokens = _tokenize(args.query)
        scored: list[dict[str, Any]] = []
        for doc in kb_docs:
            haystack = " ".join(
                [
                    doc["title"],
                    doc["service"],
                    doc["category"],
                    " ".join(doc["tags"]),
                    doc["content"],
                ]
            )
            doc_tokens = _tokenize(haystack)
            overlap = query_tokens & doc_tokens
            if not overlap:
                continue
            score = round(len(overlap) / max(len(query_tokens), 1), 3)
            # Boost exact service or tag matches
            if any(t in doc["service"].lower() for t in query_tokens):
                score = round(score + 0.5, 3)
            scored.append({**doc, "relevance_score": score})

        scored.sort(key=lambda d: d["relevance_score"], reverse=True)
        top_docs = scored[:3]
        return {
            "query": args.query,
            "total_matches": len(scored),
            "documents": top_docs,
        }

    async def get_service_status(args: BaseModel) -> dict[str, Any]:
        assert isinstance(args, GetServiceStatusInput)
        key = args.service_name.lower()
        record = services_data.get(key)
        if record is None:
            available = ", ".join(sorted(services_data.keys()))
            raise ToolFatalError(
                f"Service '{args.service_name}' not found. Available services: {available}"
            )
        return dict(record)

    async def create_incident(args: BaseModel) -> dict[str, Any]:
        assert isinstance(args, CreateIncidentInput)
        seq = store.next_incident_sequence()
        year = datetime.now(timezone.utc).year
        incident_id = f"INC-{year}-{seq:04d}"
        record = IncidentRecord(
            incident_id=incident_id,
            title=args.title,
            description=args.description,
            severity=args.severity,
            status="OPEN",
        )
        store.create_incident(record)
        return {
            "incident_id": record.incident_id,
            "title": record.title,
            "description": record.description,
            "severity": record.severity.value,
            "status": "OPEN",
            "created_at": record.created_at.isoformat(),
        }

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="search_knowledge_base",
            description="Search internal operations documentation, runbooks, and incident policies.",
            input_model=SearchKnowledgeBaseInput,
            output_model=SearchKnowledgeBaseOutput,
            handler=search_knowledge_base,
            requires_approval=False,
            retryable=True,
        )
    )
    registry.register(
        ToolSpec(
            name="get_service_status",
            description="Retrieve live health status, latency, error rate, and active alerts for a service.",
            input_model=GetServiceStatusInput,
            output_model=GetServiceStatusOutput,
            handler=get_service_status,
            requires_approval=False,
            retryable=True,
        )
    )
    registry.register(
        ToolSpec(
            name="create_incident",
            description="Create an incident ticket in the external incident management system. Requires explicit user approval.",
            input_model=CreateIncidentInput,
            output_model=CreateIncidentOutput,
            handler=create_incident,
            requires_approval=True,
            retryable=False,
        )
    )
    return registry
