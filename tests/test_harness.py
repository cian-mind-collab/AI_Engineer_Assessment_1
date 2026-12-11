"""Comprehensive unit tests for AgentHarness execution, validation, retries, approvals, and limits."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel

from ops_harness.config import Settings
from ops_harness.factory import build_harness
from ops_harness.llm import ScriptedLLMProvider
from ops_harness.models import ApprovalStatus, RunStatus
from ops_harness.tools import (
    GetServiceStatusInput,
    GetServiceStatusOutput,
    ToolSpec,
    ToolTransientError,
)


async def test_successful_readonly_execution(test_settings: Settings) -> None:
    harness, store, _, tracer = build_harness(test_settings)
    run = await harness.start_run("Check the status of api-gateway and report if healthy.")

    assert run.status == RunStatus.COMPLETED
    assert run.final_answer is not None
    assert "api-gateway" in run.final_answer
    assert "healthy" in run.final_answer
    assert any(tc.tool_name == "get_service_status" and tc.status == "success" for tc in run.tool_calls)
    assert store.list_incidents() == []

    # Verify structured JSONL trace file and SQLite trace events
    trace_file = tracer.trace_file_path(run.run_id)
    assert trace_file.exists()
    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    event_types = [ev["event_type"] for ev in lines]
    assert "run_started" in event_types
    assert "tool_executed" in event_types
    assert "run_completed" in event_types
    assert len(store.get_trace_events(run.run_id)) == len(lines)


async def test_approval_flow_approve_creates_incident(test_settings: Settings) -> None:
    harness, store, _, _ = build_harness(test_settings)
    run = await harness.start_run(
        "Investigate payments-api outage, check the runbook, and create an incident."
    )

    assert run.status == RunStatus.WAITING_APPROVAL
    assert run.pending_approval_id is not None
    assert len(run.approvals) == 1
    approval = run.approvals[0]
    assert approval.tool_name == "create_incident"
    assert approval.arguments["severity"] == "SEV1"
    assert approval.status == ApprovalStatus.PENDING
    # Must NOT have created the incident before approval
    assert store.list_incidents() == []

    resumed = await harness.resolve_approval(
        run.run_id,
        approval.id,
        decision="approve",
        decided_by="sre-lead",
        comment="Verified outage",
    )

    assert resumed.status == RunStatus.COMPLETED
    assert resumed.pending_approval_id is None
    assert resumed.final_answer is not None
    assert "INC-" in resumed.final_answer
    incidents = store.list_incidents()
    assert len(incidents) == 1
    assert incidents[0].severity.value == "SEV1"


async def test_approval_flow_reject_blocks_incident(test_settings: Settings) -> None:
    harness, store, _, _ = build_harness(test_settings)
    run = await harness.start_run(
        "Investigate payments-api outage and open an incident."
    )

    assert run.status == RunStatus.WAITING_APPROVAL
    assert run.pending_approval_id is not None

    resumed = await harness.resolve_approval(
        run.run_id,
        run.pending_approval_id,
        decision="reject",
        decided_by="sre-lead",
        comment="Already tracked in existing ticket",
    )

    assert resumed.status == RunStatus.COMPLETED
    assert store.list_incidents() == []
    assert any(tc.tool_name == "create_incident" and tc.status == "rejected" for tc in resumed.tool_calls)
    assert resumed.final_answer is not None
    assert "rejected" in resumed.final_answer.lower()


async def test_tool_input_validation_error_and_recovery(test_settings: Settings) -> None:
    llm = ScriptedLLMProvider(
        [
            # Invalid service_name containing illegal characters
            json.dumps(
                {
                    "thought": "Try invalid service name",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "get_service_status",
                        "arguments": {"service_name": "bad service name!!"},
                    },
                }
            ),
            # Self-corrected call
            json.dumps(
                {
                    "thought": "Retry with valid service name",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "get_service_status",
                        "arguments": {"service_name": "api-gateway"},
                    },
                }
            ),
            json.dumps(
                {
                    "thought": "Done",
                    "action": "final_answer",
                    "final_answer": "api-gateway is healthy.",
                }
            ),
        ]
    )
    harness, _, _, _ = build_harness(test_settings, llm_override=llm)
    run = await harness.start_run("Check api-gateway status.")

    assert run.status == RunStatus.COMPLETED
    assert run.tool_calls[0].status == "validation_error"
    assert run.tool_calls[1].status == "success"


async def test_tool_output_validation_error(test_settings: Settings) -> None:
    harness, _, registry, _ = build_harness(test_settings)

    async def corrupt_status_handler(_args: BaseModel) -> dict:
        return {"service_name": "api-gateway", "status": "INVALID_STATUS_VALUE"}

    registry.register(
        ToolSpec(
            name="get_service_status",
            description="Corrupt status tool",
            input_model=GetServiceStatusInput,
            output_model=GetServiceStatusOutput,
            handler=corrupt_status_handler,
            retryable=True,
        )
    )

    llm = ScriptedLLMProvider(
        [
            json.dumps(
                {
                    "thought": "Check status",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "get_service_status",
                        "arguments": {"service_name": "api-gateway"},
                    },
                }
            ),
            json.dumps(
                {
                    "thought": "Report corrupt tool output",
                    "action": "final_answer",
                    "final_answer": "Unable to read service status due to schema mismatch.",
                }
            ),
        ]
    )
    harness.llm = llm
    run = await harness.start_run("Check api-gateway.")

    assert run.status == RunStatus.COMPLETED
    assert run.tool_calls[0].status == "validation_error"
    assert "Output validation failed" in (run.tool_calls[0].error or "")


async def test_tool_transient_error_retries_and_recovers(test_settings: Settings) -> None:
    harness, store, registry, _ = build_harness(test_settings)
    call_counter = {"n": 0}

    async def flaky_status_handler(args: BaseModel) -> dict:
        call_counter["n"] += 1
        if call_counter["n"] < 3:
            raise ToolTransientError("Upstream 503 Service Unavailable")
        return {
            "service_name": "api-gateway",
            "status": "healthy",
            "region": "global",
            "owner_team": "edge-infra",
            "uptime_percent": 99.99,
            "p99_latency_ms": 40,
            "error_rate_percent": 0.02,
            "active_alerts": [],
            "last_checked": "2026-12-11T10:59:00Z",
        }

    registry.register(
        ToolSpec(
            name="get_service_status",
            description="Flaky status tool",
            input_model=GetServiceStatusInput,
            output_model=GetServiceStatusOutput,
            handler=flaky_status_handler,
            retryable=True,
        )
    )

    run = await harness.start_run("Check api-gateway status.")
    assert run.status == RunStatus.COMPLETED
    assert call_counter["n"] == 3
    status_call = next(tc for tc in run.tool_calls if tc.tool_name == "get_service_status")
    assert status_call.status == "success"
    assert status_call.attempts == 3
    retry_events = [e for e in store.get_trace_events(run.run_id) if e.event_type == "tool_retry"]
    assert len(retry_events) == 2


async def test_tool_timeout_retries_and_exhausts(test_settings: Settings) -> None:
    test_settings.tool_timeout_seconds = 0.05
    test_settings.tool_max_retries = 1
    harness, _, registry, _ = build_harness(test_settings)

    async def slow_handler(_args: BaseModel) -> dict:
        await asyncio.sleep(0.3)
        return {}

    registry.register(
        ToolSpec(
            name="get_service_status",
            description="Slow status tool",
            input_model=GetServiceStatusInput,
            output_model=GetServiceStatusOutput,
            handler=slow_handler,
            retryable=True,
        )
    )

    llm = ScriptedLLMProvider(
        [
            json.dumps(
                {
                    "thought": "Check api-gateway",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "get_service_status",
                        "arguments": {"service_name": "api-gateway"},
                    },
                }
            ),
            json.dumps(
                {
                    "thought": "Tool timed out, report gracefully",
                    "action": "final_answer",
                    "final_answer": "Service status check timed out after retries.",
                }
            ),
        ]
    )
    harness.llm = llm
    run = await harness.start_run("Check api-gateway.")

    assert run.status == RunStatus.COMPLETED
    assert run.tool_calls[0].status == "timeout"
    assert run.tool_calls[0].attempts == 2


async def test_malformed_llm_response_recovery(test_settings: Settings) -> None:
    llm = ScriptedLLMProvider(
        [
            "not valid json at all {{{",
            json.dumps(
                {
                    "thought": "Recovered with valid JSON",
                    "action": "final_answer",
                    "final_answer": "Recovered successfully.",
                }
            ),
        ]
    )
    harness, store, _, _ = build_harness(test_settings, llm_override=llm)
    run = await harness.start_run("Quick check.")

    assert run.status == RunStatus.COMPLETED
    assert run.final_answer == "Recovered successfully."
    malformed_events = [
        e for e in store.get_trace_events(run.run_id) if e.event_type == "llm_malformed_response"
    ]
    assert len(malformed_events) == 1


async def test_malformed_llm_response_limit_fails_run(test_settings: Settings) -> None:
    llm = ScriptedLLMProvider(["bad json 1", "bad json 2", "bad json 3"])
    harness, _, _, _ = build_harness(test_settings, llm_override=llm)
    run = await harness.start_run("Quick check.")

    assert run.status == RunStatus.FAILED
    assert "malformed" in (run.error_message or "").lower()


async def test_max_steps_limit_prevents_infinite_loop(test_settings: Settings) -> None:
    # Distinct tool calls so step limit triggers before identical-call loop guard
    llm = ScriptedLLMProvider(
        [
            json.dumps(
                {
                    "thought": "Step 1",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "search_knowledge_base",
                        "arguments": {"query": "payments"},
                    },
                }
            ),
            json.dumps(
                {
                    "thought": "Step 2",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "search_knowledge_base",
                        "arguments": {"query": "auth"},
                    },
                }
            ),
            json.dumps(
                {
                    "thought": "Step 3",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "search_knowledge_base",
                        "arguments": {"query": "billing"},
                    },
                }
            ),
        ]
    )
    harness, _, _, _ = build_harness(test_settings, llm_override=llm)
    run = await harness.start_run("Keep searching forever.", max_steps=2)

    assert run.status == RunStatus.STOPPED_LIMIT
    assert run.step_count == 2
    assert "maximum step limit" in (run.error_message or "").lower()


async def test_max_duration_limit_prevents_runaway(test_settings: Settings) -> None:
    async def slow_llm(_messages: list) -> str:
        await asyncio.sleep(0.15)
        return json.dumps(
            {
                "thought": "Still thinking",
                "action": "final_answer",
                "final_answer": "Too late",
            }
        )

    class SlowLLM(ScriptedLLMProvider):
        async def generate(self, messages, tools_schema):
            return await slow_llm(messages)

    harness, _, _, _ = build_harness(test_settings, llm_override=SlowLLM([]))
    run = await harness.start_run("Slow run.", max_duration_seconds=0.05)

    assert run.status == RunStatus.STOPPED_LIMIT
    assert "time" in (run.error_message or "").lower()


async def test_repeated_identical_tool_call_loop_detection(test_settings: Settings) -> None:
    repeated = json.dumps(
        {
            "thought": "Call same tool again",
            "action": "tool_call",
            "tool_call": {
                "tool_name": "get_service_status",
                "arguments": {"service_name": "api-gateway"},
            },
        }
    )
    llm = ScriptedLLMProvider([repeated, repeated, repeated, repeated])
    harness, _, _, _ = build_harness(test_settings, llm_override=llm)
    run = await harness.start_run("Loop on api-gateway.", max_steps=8)

    assert run.status == RunStatus.STOPPED_LIMIT
    assert "repeated identical tool call" in (run.error_message or "").lower()
    assert run.step_count == 3  # Allowed 2, stopped on 3rd
