"""Pluggable LLM provider abstractions: OpenAI-compatible, Deterministic Mock, and Scripted."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from ops_harness.models import AgentMessage

SYSTEM_PROMPT_TEMPLATE = """You are an Operations Assistant running inside a safety-controlled Agent Harness.
You MUST respond with a single valid JSON object matching one of these two shapes and NO surrounding markdown:

1. Call a tool:
{{
  "thought": "brief reasoning for this step",
  "action": "tool_call",
  "tool_call": {{
    "tool_name": "<one of the registered tool names>",
    "arguments": {{ ... }}
  }}
}}

2. Provide the final answer:
{{
  "thought": "brief reasoning",
  "action": "final_answer",
  "final_answer": "concise operational summary and recommendations"
}}

Rules:
- Only call tools listed below and strictly follow their JSON parameter schemas.
- Always gather evidence (service status / runbooks) before proposing create_incident.
- If a tool call is rejected by the user, respect the decision and summarize without retrying it.

Available tools:
{tools_json}
"""


class LLMProvider(ABC):
    """Abstract interface for an LLM backend returning raw text decisions."""

    @abstractmethod
    async def generate(
        self,
        messages: list[AgentMessage],
        tools_schema: list[dict[str, Any]],
    ) -> str:
        """Generate the next raw JSON decision string."""


class OpenAILLMProvider(LLMProvider):
    """OpenAI-compatible HTTP chat completions provider."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPS_HARNESS_OPENAI_API_KEY is required for the 'openai' provider.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate(
        self,
        messages: list[AgentMessage],
        tools_schema: list[dict[str, Any]],
    ) -> str:
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            tools_json=json.dumps(tools_schema, indent=2)
        )
        wire_messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = "user" if msg.role == "tool" else msg.role
            prefix = f"[TOOL RESULT: {msg.tool_name}]\n" if msg.role == "tool" else ""
            wire_messages.append({"role": role, "content": f"{prefix}{msg.content}"})

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": wire_messages,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        host = (urlparse(self.base_url).hostname or "").lower()
        is_local = host in ("localhost", "127.0.0.1", "::1")
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            trust_env=not is_local,
        ) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        return str(data["choices"][0]["message"]["content"])


class ScriptedLLMProvider(LLMProvider):
    """Deterministic scripted provider for tests (supports strings or callables)."""

    def __init__(self, responses: list[str | Callable[[list[AgentMessage]], str]]) -> None:
        self._responses = list(responses)
        self.call_count = 0

    async def generate(
        self,
        messages: list[AgentMessage],
        tools_schema: list[dict[str, Any]],
    ) -> str:
        idx = min(self.call_count, len(self._responses) - 1)
        self.call_count += 1
        item = self._responses[idx]
        return item(messages) if callable(item) else item


KNOWN_SERVICES = [
    "payments-api",
    "auth-service",
    "checkout-worker",
    "api-gateway",
    "search-indexer",
    "notification-gateway",
    "billing-db",
]


class MockOpsLLMProvider(LLMProvider):
    """
    Rule-based local LLM simulator for zero-dependency execution and demos.

    Follows realistic SRE triage workflow:
    1. Check mentioned service status (get_service_status).
    2. Look up relevant runbook / policy (search_knowledge_base).
    3. If service is unhealthy and incident creation is warranted, propose create_incident.
    4. Produce a structured operational summary as final_answer.
    """

    async def generate(
        self,
        messages: list[AgentMessage],
        tools_schema: list[dict[str, Any]],
    ) -> str:
        objective = next((m.content for m in messages if m.role == "user"), "")
        obj_lower = objective.lower()

        # Inspect previous tool results
        service_results: dict[str, dict[str, Any]] = {}
        kb_results: list[dict[str, Any]] = []
        incident_result: dict[str, Any] | None = None
        incident_rejected = False
        kb_called = False

        for m in messages:
            if m.role != "tool":
                continue
            try:
                parsed = json.loads(m.content)
            except json.JSONDecodeError:
                continue

            if m.tool_name == "get_service_status" and parsed.get("ok"):
                data = parsed["data"]
                service_results[data["service_name"]] = data
            elif m.tool_name == "search_knowledge_base":
                kb_called = True
                if parsed.get("ok"):
                    kb_results = parsed["data"].get("documents", [])
            elif m.tool_name == "create_incident":
                if parsed.get("ok"):
                    incident_result = parsed["data"]
                elif parsed.get("rejected"):
                    incident_rejected = True

        # Detect target service in objective
        mentioned_service = next((s for s in KNOWN_SERVICES if s in obj_lower), None)
        if not mentioned_service:
            # Also match shorthand like "payments" or "auth"
            shorthand = {
                "payment": "payments-api",
                "auth": "auth-service",
                "checkout": "checkout-worker",
                "gateway": "api-gateway",
                "search": "search-indexer",
                "notification": "notification-gateway",
                "billing": "billing-db",
            }
            for kw, svc in shorthand.items():
                if re.search(rf"\b{kw}", obj_lower):
                    mentioned_service = svc
                    break

        # Step 1: Check service status if a service is mentioned
        if mentioned_service and mentioned_service not in service_results:
            return json.dumps(
                {
                    "thought": f"Check live status and metrics for {mentioned_service} first.",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "get_service_status",
                        "arguments": {"service_name": mentioned_service},
                    },
                }
            )

        # Step 2: Consult knowledge base if runbook/policy/outage/degraded/incident is relevant
        svc_info = service_results.get(mentioned_service) if mentioned_service else None
        needs_kb = (
            not kb_called
            and (
                mentioned_service is None
                or (svc_info is not None and svc_info["status"] != "healthy")
                or any(w in obj_lower for w in ("runbook", "policy", "severity", "incident", "doc", "guide"))
            )
        )
        if needs_kb:
            query = f"{mentioned_service} {svc_info['status']} runbook" if (mentioned_service and svc_info) else objective[:80]
            return json.dumps(
                {
                    "thought": "Search internal knowledge base for relevant runbooks and severity policy.",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "search_knowledge_base",
                        "arguments": {"query": query},
                    },
                }
            )

        # Step 3: Propose incident creation when service is unhealthy & incident requested/warranted
        wants_incident = any(
            w in obj_lower for w in ("incident", "escalate", "investigate", "outage", "open", "page")
        )
        if (
            svc_info is not None
            and svc_info["status"] in ("outage", "degraded")
            and wants_incident
            and incident_result is None
            and not incident_rejected
        ):
            severity = "SEV1" if svc_info["status"] == "outage" else "SEV2"
            alerts = "; ".join(svc_info.get("active_alerts", [])) or "No specific alert text"
            runbook_ref = kb_results[0]["doc_id"] if kb_results else "N/A"
            return json.dumps(
                {
                    "thought": f"{svc_info['service_name']} is in '{svc_info['status']}' state. Per runbook {runbook_ref}, open a {severity} incident.",
                    "action": "tool_call",
                    "tool_call": {
                        "tool_name": "create_incident",
                        "arguments": {
                            "title": f"{svc_info['service_name']} {svc_info['status']} ({svc_info['error_rate_percent']}% error rate)",
                            "description": (
                                f"Service {svc_info['service_name']} in {svc_info['region']} (owner: {svc_info['owner_team']}) "
                                f"is reporting status={svc_info['status']}, p99={svc_info['p99_latency_ms']}ms, "
                                f"error_rate={svc_info['error_rate_percent']}%. Active alerts: {alerts}. "
                                f"Reference runbook: {runbook_ref}."
                            ),
                            "severity": severity,
                        },
                    },
                }
            )

        # Step 4: Final answer
        summary_parts: list[str] = []
        if svc_info:
            summary_parts.append(
                f"Service `{svc_info['service_name']}` is currently **{svc_info['status']}** "
                f"(uptime {svc_info['uptime_percent']}%, p99 latency {svc_info['p99_latency_ms']}ms, "
                f"error rate {svc_info['error_rate_percent']}%)."
            )
            if svc_info.get("active_alerts"):
                summary_parts.append("Active alerts: " + "; ".join(svc_info["active_alerts"]) + ".")
        if kb_results:
            top = kb_results[0]
            summary_parts.append(f"Runbook `{top['doc_id']}` ({top['title']}): {top['content']}")
        if incident_result:
            summary_parts.append(
                f"Incident `{incident_result['incident_id']}` ({incident_result['severity']}) "
                f"has been created with status {incident_result['status']}."
            )
        elif incident_rejected:
            summary_parts.append(
                "Incident creation was rejected by the operator; no incident was filed."
            )
        elif not summary_parts:
            summary_parts.append("No matching service status or knowledge base entries were found for the objective.")

        return json.dumps(
            {
                "thought": "All relevant checks completed; returning final operational summary.",
                "action": "final_answer",
                "final_answer": "\n".join(summary_parts),
            }
        )
