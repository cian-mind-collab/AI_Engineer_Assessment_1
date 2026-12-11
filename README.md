# Operations Assistant Agent Harness

A production-structured **Agent Harness** for an Operations Assistant, designed to evaluate and demonstrate robust **agent-loop orchestration, persistent state management, strict tool I/O validation, error handling, safety guardrails (human-in-the-loop approvals), observability, and automated testing**.

---

## Features

- **Dual Interfaces**: Run objectives via **REST API (FastAPI)** or **Interactive CLI (`ops-agent`)**.
- **Pluggable LLM Layer**:
  - `mock` (default): Deterministic local operations simulator — zero API keys required to run and test immediately.
  - `openai`: Any OpenAI-compatible `/chat/completions` API (OpenAI, DeepSeek, OpenRouter, etc.).
- **Three Validated Mock Tools**:
  - `search_knowledge_base(query)` — searches internal operations runbooks & severity policies ([knowledge_base.json](data/knowledge_base.json)).
  - `get_service_status(service_name)` — returns live-like health, latency, error rate, and alerts ([services.json](data/services.json)).
  - `create_incident(title, description, severity)` — creates an incident ticket in SQLite (`INC-YYYY-XXXX`); **gated by mandatory human-in-the-loop approval** and marked non-retryable to prevent duplicate tickets.
- **Strict Input & Output Validation**: Every tool enforces Pydantic v2 schemas (`extra="forbid"`) on both arguments and return payloads.
- **Resilience & Guardrails**:
  - Per-tool timeouts (`asyncio.wait_for`) and exponential-backoff retries for transient errors/timeouts.
  - Malformed LLM JSON recovery with bounded consecutive-error limit (`max_consecutive_malformed`).
  - Infinite-loop prevention via `max_steps`, `max_duration_seconds`, and repeated identical tool-call detection (`max_identical_calls`).
- **Observability**: Every run emits structured trace events to SQLite (`trace_events`), per-run JSONL files (`logs/traces/<run_id>.jsonl`), Python logs, and `GET /api/v1/runs/{run_id}/trace`.

---

## Project Structure

```text
.
├── data/
│   ├── knowledge_base.json       # Mock internal runbooks & policies
│   ├── services.json             # Mock service telemetry dataset
│   └── sample_scenarios.json     # Sample evaluation objectives
├── docs/
│   └── DESIGN_REPORT.md          # Architecture, DB schema, env vars, limitations & roadmap
├── postman/
│   ├── ops_agent_harness.postman_collection.json
│   └── local.postman_environment.json
├── src/ops_harness/
│   ├── api.py                    # FastAPI server
│   ├── cli.py                    # Typer + Rich CLI
│   ├── config.py                 # Environment-backed Settings
│   ├── factory.py                # Dependency wiring
│   ├── harness.py                # Core AgentHarness loop & safety controls
│   ├── llm.py                    # LLMProvider (OpenAI, Mock, Scripted)
│   ├── models.py                 # State machine enums & domain schemas
│   ├── storage.py                # SQLite relational persistence
│   ├── tools.py                  # ToolRegistry & 3 validated mock tools
│   └── tracing.py                # JSONL + SQLite + logging tracer
├── tests/
│   ├── conftest.py
│   ├── test_harness.py           # Unit tests (success, errors, retries, approvals, limits)
│   └── test_api_and_cli.py       # API & CLI integration tests
├── .env.example
└── pyproject.toml
```

---

## Quick Start

### 1. Setup Environment

Requires **Python 3.11+**.

```bash
# Using uv (recommended)
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"

# Or using standard venv + pip
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optionally copy `.env.example` to `.env` if you want to switch to a real OpenAI-compatible LLM (`OPS_HARNESS_LLM_PROVIDER=openai` and `OPS_HARNESS_OPENAI_API_KEY=...`).

### 2. Run the Test Suite

```bash
pytest -v
```

### 3. Run via CLI

```bash
# List registered tools and approval policies
ops-agent tools

# Read-only service health check
ops-agent run "Check the status of api-gateway and summarize whether any action is required."

# Outage investigation (pauses and prompts interactively before create_incident)
ops-agent run "Investigate payments-api outage, check the internal runbook, and create an incident."

# Non-interactive modes
ops-agent run "Investigate auth-service degraded status and open an incident." --auto-approve
ops-agent run "Investigate payments-api outage and open an incident." --deny-approvals

# Inspect created incidents or a run's structured trace
ops-agent incidents
ops-agent trace <run_id>
```

### 4. Run the REST API Server

```bash
ops-agent serve --port 8000
# Interactive Swagger UI: http://localhost:8000/docs
```

Example `curl` flow for Human-in-the-Loop approval:

```bash
# 1. Start run (pauses in waiting_approval before create_incident)
curl -s -X POST http://localhost:8000/api/v1/runs \
  -H "Content-Type: application/json" \
  -d '{"objective": "Investigate payments-api outage and create an incident."}' | jq

# 2. Approve (or reject) using run_id and pending_approval_id from step 1
curl -s -X POST http://localhost:8000/api/v1/runs/<run_id>/approvals/<approval_id> \
  -H "Content-Type: application/json" \
  -d '{"decision": "approve", "decided_by": "oncall-engineer", "comment": "Confirmed outage"}' | jq

# 3. Inspect structured execution trace
curl -s http://localhost:8000/api/v1/runs/<run_id>/trace | jq
```

### 5. Import Postman Collection

Import both files from `postman/`:
- `postman/ops_agent_harness.postman_collection.json`
- `postman/local.postman_environment.json`

The collection includes test scripts that automatically capture `run_id` and `approval_id` across requests.

---

## Documentation

See [docs/DESIGN_REPORT.md](docs/DESIGN_REPORT.md) for the full design document covering:
- High-level architecture & execution state machine
- Relational database design (ER diagram & table definitions)
- Technology stack rationale
- Environment variables reference
- Current limitations & proposed future improvements
