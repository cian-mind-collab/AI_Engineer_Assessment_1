"""Core Agent Harness: LLM-tool execution loop, state machine, retries, limits, and HITL approvals."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from ops_harness.config import Settings
from ops_harness.llm import LLMProvider
from ops_harness.models import (
    AgentMessage,
    AgentRun,
    ApprovalRequest,
    ApprovalStatus,
    LLMDecision,
    RunStatus,
    ToolExecutionRecord,
    utc_now,
)
from ops_harness.storage import StateStore
from ops_harness.tools import (
    ToolFatalError,
    ToolInputValidationError,
    ToolOutputValidationError,
    ToolRegistry,
    ToolSpec,
    ToolTransientError,
)
from ops_harness.tracing import ExecutionTracer


class ApprovalNotFoundError(Exception):
    """Raised when an approval request cannot be found or is not pending."""


class InvalidRunStateError(Exception):
    """Raised when an operation is invalid for the run's current state."""


class MalformedLLMResponseError(Exception):
    """Raised when raw LLM output cannot be parsed into a valid LLMDecision."""


def parse_llm_decision(raw_text: str) -> LLMDecision:
    """Parse and strictly validate a raw LLM output string into an LLMDecision."""
    cleaned = raw_text.strip()
    # Strip optional markdown code fences (```json ... ```)
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise MalformedLLMResponseError(f"Invalid JSON from LLM: {exc}") from exc

    if not isinstance(payload, dict):
        raise MalformedLLMResponseError(
            f"LLM response must be a JSON object, got {type(payload).__name__}."
        )

    try:
        decision = LLMDecision.model_validate(payload)
    except ValidationError as exc:
        raise MalformedLLMResponseError(f"LLM JSON failed schema validation: {exc}") from exc

    if decision.action == "tool_call" and decision.tool_call is None:
        raise MalformedLLMResponseError("action='tool_call' requires a 'tool_call' object.")
    if decision.action == "final_answer" and not (decision.final_answer and decision.final_answer.strip()):
        raise MalformedLLMResponseError("action='final_answer' requires a non-empty 'final_answer'.")

    return decision


class AgentHarness:
    """Orchestrates the Operations Assistant LLM-tool execution loop with safety guardrails."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: StateStore,
        registry: ToolRegistry,
        llm: LLMProvider,
        tracer: ExecutionTracer,
    ) -> None:
        self.settings = settings
        self.store = store
        self.registry = registry
        self.llm = llm
        self.tracer = tracer

    async def start_run(
        self,
        objective: str,
        *,
        max_steps: int | None = None,
        max_duration_seconds: float | None = None,
    ) -> AgentRun:
        """Create a new run for the user objective and execute until completion or approval pause."""
        cleaned_objective = objective.strip()
        if not cleaned_objective:
            raise ValueError("Objective must not be empty.")

        run = AgentRun(
            objective=cleaned_objective,
            status=RunStatus.RUNNING,
            max_steps=max_steps if max_steps is not None else self.settings.max_steps,
            max_duration_seconds=(
                max_duration_seconds
                if max_duration_seconds is not None
                else self.settings.max_duration_seconds
            ),
        )
        self.store.create_run(run)

        user_msg = AgentMessage(role="user", content=cleaned_objective, step=0)
        self._append_message(run, user_msg)

        self.tracer.emit(
            trace_id=run.trace_id,
            run_id=run.run_id,
            step=0,
            event_type="run_started",
            payload={
                "objective": cleaned_objective,
                "max_steps": run.max_steps,
                "max_duration_seconds": run.max_duration_seconds,
            },
        )
        return await self._execute_loop(run)

    async def resolve_approval(
        self,
        run_id: str,
        approval_id: str,
        *,
        decision: Literal["approve", "reject"],
        decided_by: str = "operator",
        comment: str | None = None,
    ) -> AgentRun:
        """Approve or reject a pending tool call and resume the agent loop."""
        run = self.store.get_run(run_id)
        if run is None:
            raise ApprovalNotFoundError(f"Run '{run_id}' not found.")
        if run.status != RunStatus.WAITING_APPROVAL:
            raise InvalidRunStateError(
                f"Run '{run_id}' is in status '{run.status.value}', not waiting_approval."
            )

        approval = next((a for a in run.approvals if a.id == approval_id), None)
        if approval is None or approval.id != run.pending_approval_id:
            raise ApprovalNotFoundError(
                f"Pending approval '{approval_id}' not found for run '{run_id}'."
            )
        if approval.status != ApprovalStatus.PENDING:
            raise InvalidRunStateError(f"Approval '{approval_id}' is already '{approval.status.value}'.")

        approval.status = (
            ApprovalStatus.APPROVED if decision == "approve" else ApprovalStatus.REJECTED
        )
        approval.decision_by = decided_by
        approval.decision_comment = comment
        approval.decided_at = utc_now()
        self.store.update_approval(approval)

        self.tracer.emit(
            trace_id=run.trace_id,
            run_id=run.run_id,
            step=approval.step,
            event_type="approval_resolved",
            payload={
                "approval_id": approval.id,
                "tool_name": approval.tool_name,
                "decision": decision,
                "decided_by": decided_by,
                "comment": comment,
            },
        )

        run.pending_approval_id = None
        run.status = RunStatus.RUNNING
        run.updated_at = utc_now()
        self.store.update_run(run)

        if decision == "reject":
            reason = comment or "User rejected the proposed action."
            record = ToolExecutionRecord(
                run_id=run.run_id,
                step=approval.step,
                tool_name=approval.tool_name,
                arguments=approval.arguments,
                status="rejected",
                attempts=0,
                error=reason,
            )
            self._record_tool_call(run, record)
            tool_payload = {"ok": False, "rejected": True, "reason": reason}
            self._append_message(
                run,
                AgentMessage(
                    role="tool",
                    tool_name=approval.tool_name,
                    step=approval.step,
                    content=json.dumps(tool_payload),
                ),
            )
        else:
            spec = self.registry.get(approval.tool_name)
            if spec is None:
                run.status = RunStatus.FAILED
                run.error_message = f"Approved tool '{approval.tool_name}' is no longer registered."
                run.updated_at = utc_now()
                self.store.update_run(run)
                return run

            validated_args = self.registry.validate_input(approval.tool_name, approval.arguments)
            await self._execute_validated_tool(run, approval.step, spec, validated_args, approval.arguments)

        return await self._execute_loop(run)

    async def _execute_loop(self, run: AgentRun) -> AgentRun:
        """Main bounded LLM -> validate -> approve/execute -> observe loop."""
        segment_start = time.monotonic()
        base_elapsed = run.elapsed_seconds
        tools_schema = self.registry.export_schemas()

        # Reconstruct prior tool call fingerprints to prevent infinite loops even across resume
        call_counts: dict[str, int] = {}
        for tc in run.tool_calls:
            if tc.status in ("success", "error", "timeout", "validation_error"):
                fp = self._fingerprint(tc.tool_name, tc.arguments)
                call_counts[fp] = call_counts.get(fp, 0) + 1

        while True:
            run.elapsed_seconds = round(base_elapsed + (time.monotonic() - segment_start), 3)

            # Guardrail 1: Time budget
            if run.elapsed_seconds >= run.max_duration_seconds:
                return self._stop_for_limit(
                    run,
                    reason="max_duration_seconds",
                    message=(
                        f"Execution stopped: elapsed time ({run.elapsed_seconds:.2f}s) "
                        f"exceeded limit ({run.max_duration_seconds:.2f}s)."
                    ),
                )

            # Guardrail 2: Step budget
            if run.step_count >= run.max_steps:
                return self._stop_for_limit(
                    run,
                    reason="max_steps",
                    message=f"Execution stopped: reached maximum step limit ({run.max_steps}).",
                )

            run.step_count += 1
            step = run.step_count
            run.updated_at = utc_now()
            self.store.update_run(run)

            # Step A: Call LLM
            llm_start = time.monotonic()
            remaining_budget = max(0.05, run.max_duration_seconds - run.elapsed_seconds)
            llm_timeout = min(self.settings.llm_timeout_seconds, remaining_budget)
            try:
                raw_response = await asyncio.wait_for(
                    self.llm.generate(run.messages, tools_schema),
                    timeout=llm_timeout,
                )
            except asyncio.TimeoutError:
                run.elapsed_seconds = round(base_elapsed + (time.monotonic() - segment_start), 3)
                if run.elapsed_seconds >= run.max_duration_seconds:
                    return self._stop_for_limit(
                        run,
                        reason="max_duration_seconds",
                        message=(
                            f"Execution stopped: LLM call timed out after exceeding "
                            f"run time budget ({run.max_duration_seconds:.2f}s)."
                        ),
                    )
                return self._fail_run(run, step, "llm_timeout", "LLM request timed out.")
            except Exception as exc:
                return self._fail_run(run, step, "llm_error", f"LLM provider error: {exc}")

            llm_duration_ms = (time.monotonic() - llm_start) * 1000.0

            # Step B: Parse and validate LLM decision
            try:
                decision = parse_llm_decision(raw_response)
            except MalformedLLMResponseError as exc:
                run.consecutive_malformed += 1
                self.tracer.emit(
                    trace_id=run.trace_id,
                    run_id=run.run_id,
                    step=step,
                    event_type="llm_malformed_response",
                    duration_ms=llm_duration_ms,
                    payload={
                        "error": str(exc),
                        "consecutive_malformed": run.consecutive_malformed,
                        "raw_preview": raw_response[:300],
                    },
                )
                if run.consecutive_malformed >= self.settings.max_consecutive_malformed:
                    return self._fail_run(
                        run,
                        step,
                        "malformed_llm_limit",
                        f"Exceeded maximum consecutive malformed LLM responses ({self.settings.max_consecutive_malformed}): {exc}",
                    )
                self._append_message(
                    run,
                    AgentMessage(
                        role="user",
                        step=step,
                        content=(
                            f"[HARNESS FEEDBACK] Your last response was invalid ({exc}). "
                            "Reply ONLY with valid JSON matching the required LLMDecision schema."
                        ),
                    ),
                )
                continue

            run.consecutive_malformed = 0
            self._append_message(
                run,
                AgentMessage(
                    role="assistant",
                    step=step,
                    content=decision.model_dump_json(),
                    metadata={"action": decision.action},
                ),
            )
            self.tracer.emit(
                trace_id=run.trace_id,
                run_id=run.run_id,
                step=step,
                event_type="llm_decision",
                duration_ms=llm_duration_ms,
                payload={
                    "action": decision.action,
                    "thought": decision.thought,
                    "tool_name": decision.tool_call.tool_name if decision.tool_call else None,
                },
            )

            # Step C: Final answer -> complete run
            if decision.action == "final_answer":
                run.status = RunStatus.COMPLETED
                run.final_answer = decision.final_answer
                run.elapsed_seconds = round(base_elapsed + (time.monotonic() - segment_start), 3)
                run.updated_at = utc_now()
                self.store.update_run(run)
                self.tracer.emit(
                    trace_id=run.trace_id,
                    run_id=run.run_id,
                    step=step,
                    event_type="run_completed",
                    payload={"steps": run.step_count, "elapsed_seconds": run.elapsed_seconds},
                )
                return run

            # Step D: Tool call validation, loop detection, approval gate, and execution
            assert decision.tool_call is not None
            tool_name = decision.tool_call.tool_name
            raw_args = decision.tool_call.arguments

            # Guardrail 3: Repeated identical tool call loop detection
            fp = self._fingerprint(tool_name, raw_args)
            call_counts[fp] = call_counts.get(fp, 0) + 1
            if call_counts[fp] > self.settings.max_identical_calls:
                run.elapsed_seconds = round(base_elapsed + (time.monotonic() - segment_start), 3)
                return self._stop_for_limit(
                    run,
                    reason="repeated_tool_call_loop",
                    message=(
                        f"Execution stopped: detected repeated identical tool call loop "
                        f"for '{tool_name}' ({call_counts[fp]} attempts)."
                    ),
                )

            spec = self.registry.get(tool_name)
            if spec is None:
                valid_names = [s.name for s in self.registry.list_specs()]
                err_msg = f"Unknown tool '{tool_name}'. Valid tools: {valid_names}"
                self._record_validation_failure(run, step, tool_name, raw_args, err_msg)
                continue

            try:
                validated_args = self.registry.validate_input(tool_name, raw_args)
            except ToolInputValidationError as exc:
                self._record_validation_failure(run, step, tool_name, raw_args, str(exc))
                continue

            # Guardrail 4: Human-in-the-loop approval gate
            if spec.requires_approval:
                approval = ApprovalRequest(
                    run_id=run.run_id,
                    step=step,
                    tool_name=tool_name,
                    arguments=validated_args.model_dump(mode="json"),
                    rationale=decision.thought,
                )
                self.store.create_approval(approval)
                run.approvals.append(approval)
                run.pending_approval_id = approval.id
                run.status = RunStatus.WAITING_APPROVAL
                run.elapsed_seconds = round(base_elapsed + (time.monotonic() - segment_start), 3)
                run.updated_at = utc_now()
                self.store.update_run(run)

                self._record_tool_call(
                    run,
                    ToolExecutionRecord(
                        run_id=run.run_id,
                        step=step,
                        tool_name=tool_name,
                        arguments=approval.arguments,
                        status="awaiting_approval",
                        attempts=0,
                    ),
                )
                self.tracer.emit(
                    trace_id=run.trace_id,
                    run_id=run.run_id,
                    step=step,
                    event_type="approval_requested",
                    payload={
                        "approval_id": approval.id,
                        "tool_name": tool_name,
                        "arguments": approval.arguments,
                        "rationale": approval.rationale,
                    },
                )
                return run

            # Execute tool with timeout, retries, and output validation
            await self._execute_validated_tool(
                run, step, spec, validated_args, validated_args.model_dump(mode="json")
            )

    async def _execute_validated_tool(
        self,
        run: AgentRun,
        step: int,
        spec: ToolSpec,
        validated_args: BaseModel,
        serialized_args: dict[str, Any],
    ) -> None:
        """Invoke a validated tool with per-call timeout, bounded retries, and output validation."""
        timeout_s = spec.timeout_seconds or self.settings.tool_timeout_seconds
        max_attempts = (1 + self.settings.tool_max_retries) if spec.retryable else 1

        start = time.monotonic()
        attempts = 0
        last_error: str | None = None
        final_status: Literal["success", "validation_error", "timeout", "error"] = "error"
        validated_output: dict[str, Any] | None = None

        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            try:
                raw_output = await asyncio.wait_for(spec.handler(validated_args), timeout=timeout_s)
                validated_output = self.registry.validate_output(spec.name, raw_output)
                final_status = "success"
                last_error = None
                break
            except asyncio.TimeoutError:
                final_status = "timeout"
                last_error = f"Tool '{spec.name}' timed out after {timeout_s:.2f}s (attempt {attempt}/{max_attempts})."
            except ToolTransientError as exc:
                final_status = "error"
                last_error = f"Transient error in '{spec.name}': {exc}"
            except ToolOutputValidationError as exc:
                final_status = "validation_error"
                last_error = str(exc)
                break  # Corrupt output schema is not safely retryable
            except ToolFatalError as exc:
                final_status = "error"
                last_error = str(exc)
                break
            except Exception as exc:
                final_status = "error"
                last_error = f"Unexpected tool error in '{spec.name}': {exc}"
                break

            # Retry with exponential backoff if more attempts remain
            if attempt < max_attempts:
                delay = self.settings.tool_retry_base_delay_seconds * (2 ** (attempt - 1))
                self.tracer.emit(
                    trace_id=run.trace_id,
                    run_id=run.run_id,
                    step=step,
                    event_type="tool_retry",
                    payload={
                        "tool_name": spec.name,
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "backoff_seconds": delay,
                        "error": last_error,
                    },
                )
                if delay > 0:
                    await asyncio.sleep(delay)

        duration_ms = (time.monotonic() - start) * 1000.0
        record = ToolExecutionRecord(
            run_id=run.run_id,
            step=step,
            tool_name=spec.name,
            arguments=serialized_args,
            status=final_status,
            attempts=attempts,
            duration_ms=round(duration_ms, 2),
            output=validated_output,
            error=last_error,
        )
        self._record_tool_call(run, record)

        self.tracer.emit(
            trace_id=run.trace_id,
            run_id=run.run_id,
            step=step,
            event_type="tool_executed",
            duration_ms=duration_ms,
            payload={
                "tool_name": spec.name,
                "status": final_status,
                "attempts": attempts,
                "error": last_error,
            },
        )

        if final_status == "success":
            tool_msg_body = {"ok": True, "data": validated_output}
        else:
            tool_msg_body = {"ok": False, "status": final_status, "error": last_error}

        self._append_message(
            run,
            AgentMessage(
                role="tool",
                tool_name=spec.name,
                step=step,
                content=json.dumps(tool_msg_body, default=str),
            ),
        )

    def _record_validation_failure(
        self,
        run: AgentRun,
        step: int,
        tool_name: str,
        raw_args: dict[str, Any],
        error_msg: str,
    ) -> None:
        record = ToolExecutionRecord(
            run_id=run.run_id,
            step=step,
            tool_name=tool_name,
            arguments=raw_args if isinstance(raw_args, dict) else {"raw": str(raw_args)},
            status="validation_error",
            attempts=0,
            error=error_msg,
        )
        self._record_tool_call(run, record)
        self.tracer.emit(
            trace_id=run.trace_id,
            run_id=run.run_id,
            step=step,
            event_type="tool_validation_failed",
            payload={"tool_name": tool_name, "error": error_msg},
        )
        self._append_message(
            run,
            AgentMessage(
                role="tool",
                tool_name=tool_name,
                step=step,
                content=json.dumps({"ok": False, "status": "validation_error", "error": error_msg}),
            ),
        )

    def _append_message(self, run: AgentRun, message: AgentMessage) -> None:
        run.messages.append(message)
        self.store.add_message(run.run_id, message)

    def _record_tool_call(self, run: AgentRun, record: ToolExecutionRecord) -> None:
        run.tool_calls.append(record)
        self.store.add_tool_call(record)

    def _stop_for_limit(self, run: AgentRun, *, reason: str, message: str) -> AgentRun:
        run.status = RunStatus.STOPPED_LIMIT
        run.error_message = message
        run.updated_at = utc_now()
        self.store.update_run(run)
        self.tracer.emit(
            trace_id=run.trace_id,
            run_id=run.run_id,
            step=run.step_count,
            event_type="limit_exceeded",
            payload={"reason": reason, "message": message},
        )
        return run

    def _fail_run(self, run: AgentRun, step: int, event_type: str, message: str) -> AgentRun:
        run.status = RunStatus.FAILED
        run.error_message = message
        run.updated_at = utc_now()
        self.store.update_run(run)
        self.tracer.emit(
            trace_id=run.trace_id,
            run_id=run.run_id,
            step=step,
            event_type=event_type,
            payload={"error": message},
        )
        return run

    @staticmethod
    def _fingerprint(tool_name: str, args: dict[str, Any]) -> str:
        return f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"
