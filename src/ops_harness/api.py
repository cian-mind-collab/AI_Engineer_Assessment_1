"""FastAPI HTTP interface for the Operations Assistant Agent Harness."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from ops_harness.config import Settings, get_settings
from ops_harness.factory import build_harness, configure_logging
from ops_harness.harness import AgentHarness, ApprovalNotFoundError, InvalidRunStateError
from ops_harness.llm import LLMProvider
from ops_harness.models import AgentRun, IncidentRecord, TraceEvent
from ops_harness.tools import ToolRegistry


class CreateRunRequest(BaseModel):
    objective: str = Field(..., min_length=3, max_length=2000, description="User operational objective.")
    max_steps: int | None = Field(default=None, ge=1, le=50)
    max_duration_seconds: float | None = Field(default=None, gt=0.1, le=300.0)


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    decided_by: str = Field(default="operator", min_length=1, max_length=100)
    comment: str | None = Field(default=None, max_length=500)


class TraceResponse(BaseModel):
    run_id: str
    trace_id: str
    trace_file: str
    events: list[TraceEvent]


def create_app(
    settings: Settings | None = None,
    *,
    llm_override: LLMProvider | None = None,
    registry_override: ToolRegistry | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    harness, store, registry, tracer = build_harness(
        cfg,
        llm_override=llm_override,
        registry_override=registry_override,
    )

    app = FastAPI(
        title="Operations Assistant Agent Harness",
        version="0.1.0",
        description=(
            "Safety-controlled LLM-tool execution harness with schema validation, "
            "timeouts/retries, execution limits, human-in-the-loop incident approvals, and structured tracing."
        ),
    )

    # Expose components on app.state for inspection/testing
    app.state.harness = harness
    app.state.store = store
    app.state.registry = registry
    app.state.tracer = tracer

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_provider": cfg.llm_provider,
            "tools": [spec.name for spec in registry.list_specs()],
        }

    @app.get("/api/v1/tools")
    async def list_tools() -> dict[str, Any]:
        return {"tools": registry.export_schemas()}

    @app.post("/api/v1/runs", response_model=AgentRun)
    async def create_run(body: CreateRunRequest) -> AgentRun:
        try:
            return await harness.start_run(
                body.objective,
                max_steps=body.max_steps,
                max_duration_seconds=body.max_duration_seconds,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/runs")
    async def list_runs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        return {"runs": store.list_runs(limit=limit)}

    @app.get("/api/v1/runs/{run_id}", response_model=AgentRun)
    async def get_run(run_id: str) -> AgentRun:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run

    @app.post("/api/v1/runs/{run_id}/approvals/{approval_id}", response_model=AgentRun)
    async def resolve_approval(
        run_id: str,
        approval_id: str,
        body: ApprovalDecisionRequest,
    ) -> AgentRun:
        try:
            return await harness.resolve_approval(
                run_id,
                approval_id,
                decision=body.decision,
                decided_by=body.decided_by,
                comment=body.comment,
            )
        except ApprovalNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidRunStateError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/v1/runs/{run_id}/trace", response_model=TraceResponse)
    async def get_run_trace(run_id: str) -> TraceResponse:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        events = store.get_trace_events(run_id)
        return TraceResponse(
            run_id=run.run_id,
            trace_id=run.trace_id,
            trace_file=str(tracer.trace_file_path(run_id)),
            events=events,
        )

    @app.get("/api/v1/incidents", response_model=list[IncidentRecord])
    async def list_incidents(limit: int = Query(default=50, ge=1, le=200)) -> list[IncidentRecord]:
        return store.list_incidents(limit=limit)

    return app
