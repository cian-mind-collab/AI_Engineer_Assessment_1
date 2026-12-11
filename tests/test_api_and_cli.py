"""Integration tests for FastAPI HTTP endpoints and Typer CLI."""

from __future__ import annotations

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ops_harness.api import create_app
from ops_harness.cli import app as cli_app
from ops_harness.config import Settings


def test_api_health_and_tools(test_settings: Settings) -> None:
    client = TestClient(create_app(test_settings))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    tools = client.get("/api/v1/tools")
    assert tools.status_code == 200
    names = {t["name"]: t for t in tools.json()["tools"]}
    assert set(names.keys()) == {
        "search_knowledge_base",
        "get_service_status",
        "create_incident",
    }
    assert names["create_incident"]["requires_approval"] is True
    assert names["get_service_status"]["requires_approval"] is False


def test_api_full_approval_and_trace_workflow(test_settings: Settings) -> None:
    client = TestClient(create_app(test_settings))

    # 1. Start outage run -> pauses for approval
    resp = client.post(
        "/api/v1/runs",
        json={"objective": "Investigate payments-api outage and open an incident."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "waiting_approval"
    run_id = body["run_id"]
    approval_id = body["pending_approval_id"]
    assert approval_id is not None

    # 2. Approve the incident creation
    approve_resp = client.post(
        f"/api/v1/runs/{run_id}/approvals/{approval_id}",
        json={"decision": "approve", "decided_by": "api-tester", "comment": "Approved"},
    )
    assert approve_resp.status_code == 200
    completed = approve_resp.json()
    assert completed["status"] == "completed"
    assert "INC-" in completed["final_answer"]

    # 3. Double-approval should return 409 Conflict
    dup_resp = client.post(
        f"/api/v1/runs/{run_id}/approvals/{approval_id}",
        json={"decision": "approve"},
    )
    assert dup_resp.status_code == 409

    # 4. Trace endpoint should return full event sequence
    trace_resp = client.get(f"/api/v1/runs/{run_id}/trace")
    assert trace_resp.status_code == 200
    events = trace_resp.json()["events"]
    event_types = [e["event_type"] for e in events]
    assert "approval_requested" in event_types
    assert "approval_resolved" in event_types
    assert "run_completed" in event_types

    # 5. Incidents endpoint should list the created incident
    inc_resp = client.get("/api/v1/incidents")
    assert inc_resp.status_code == 200
    assert len(inc_resp.json()) == 1


def test_cli_run_with_auto_approve_and_deny(test_settings: Settings, monkeypatch) -> None:
    monkeypatch.setenv("OPS_HARNESS_LLM_PROVIDER", "mock")
    monkeypatch.setenv("OPS_HARNESS_DATABASE_PATH", str(test_settings.database_path))
    monkeypatch.setenv("OPS_HARNESS_TRACE_DIR", str(test_settings.trace_dir))
    monkeypatch.setenv("OPS_HARNESS_KNOWLEDGE_BASE_PATH", str(test_settings.knowledge_base_path))
    monkeypatch.setenv("OPS_HARNESS_SERVICES_DATA_PATH", str(test_settings.services_data_path))

    runner = CliRunner()

    tools_res = runner.invoke(cli_app, ["tools"])
    assert tools_res.exit_code == 0
    assert "create_incident" in tools_res.stdout

    deny_res = runner.invoke(
        cli_app,
        ["run", "Investigate payments-api outage and create an incident.", "--deny-approvals"],
    )
    assert deny_res.exit_code == 0
    assert "completed" in deny_res.stdout.lower()

    approve_res = runner.invoke(
        cli_app,
        ["run", "Investigate payments-api outage and create an incident.", "--auto-approve"],
    )
    assert approve_res.exit_code == 0
    assert "INC-" in approve_res.stdout
