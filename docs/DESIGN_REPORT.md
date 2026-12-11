# Operations Assistant Agent Harness — Design Report

## 1. High-Level Concept & Architecture

The **Operations Assistant Agent Harness** separates **LLM reasoning** from **execution control, safety enforcement, and state persistence**. Rather than allowing an LLM to invoke external systems directly, every turn passes through a deterministic, policy-enforcing harness:

```mermaid
flowchart TD
    User["User (REST API / CLI)"] --> Harness["AgentHarness Orchestrator"]
    Harness --> Limits{"Step, Time & Loop Guards"}
    Limits -- "Exceeded" --> Stop["STOPPED_LIMIT"]
    Limits -- "Within Budget" --> LLM["LLMProvider (OpenAI / Mock)"]
    LLM --> Parse{"Parse & Validate LLMDecision"}
    Parse -- "Malformed (< max)" --> Feedback["Append Corrective Feedback"] --> Limits
    Parse -- "Malformed (>= max)" --> Fail["FAILED"]
    Parse -- "final_answer" --> Done["COMPLETED"]
    Parse -- "tool_call" --> ValidateIn{"Validate Tool & Input Schema"}
    ValidateIn -- "Invalid" --> ErrObs["Record Validation Error -> Observe"] --> Limits
    ValidateIn -- "Valid" --> Gate{"Requires Approval?"}
    Gate -- "Yes (create_incident)" --> Pause["Persist WAITING_APPROVAL"]
    Pause --> Human["Operator Approve / Reject"]
    Human -- "Reject" --> RejObs["Record Rejection -> Observe"] --> Limits
    Human -- "Approve" --> Exec["Execute Tool (Timeout + Retry)"]
    Gate -- "No" --> Exec
    Exec --> ValidateOut{"Validate Output Schema"}
    ValidateOut --> Obs["Persist Record, Trace & Message"] --> Limits
```

### Key Design Principles
1. **Explicit State Machine**: Every run transitions through well-defined states (`pending` -> `running` -> `waiting_approval` -> `completed` | `failed` | `stopped_limit`), persisted in SQLite after every state change so runs can pause indefinitely for human approval and resume cleanly across stateless HTTP requests.
2. **Defense-in-Depth Validation**:
   - **LLM Output Contract**: Raw LLM strings are parsed and validated against `LLMDecision` (Pydantic v2, `extra="forbid"`). Malformed outputs receive corrective feedback up to `max_consecutive_malformed` before failing cleanly.
   - **Tool Input & Output Contracts**: Every tool declares both `input_model` and `output_model`. Invalid arguments never reach tool handlers; corrupt tool outputs never leak into agent memory.
3. **Failure Isolation & Smart Retries**:
   - Tools execute inside `asyncio.wait_for` with per-tool timeouts.
   - Only `retryable=True` tools retry on `asyncio.TimeoutError` or `ToolTransientError` using exponential backoff.
   - Mutating tools (`create_incident`) are explicitly marked `retryable=False` to prevent duplicate incident creation on ambiguous network failures.
4. **Human-in-the-Loop (HITL) Safety Gate**:
   - High-impact tools declare `requires_approval=True`.
   - Before execution, the harness persists an `ApprovalRequest` containing exact validated arguments and rationale, pauses the run, and requires an explicit `approve` or `reject` decision.
   - Rejections are fed back into the agent loop as structured tool observations so the assistant concludes gracefully instead of looping.
5. **Multi-Layer Loop Prevention**:
   - Hard `max_steps` ceiling.
   - Hard `max_duration_seconds` wall-clock budget (also bounds remaining LLM timeout).
   - Identical tool-call fingerprinting (`max_identical_calls`) to halt degenerate loops early.

---

## 2. Database Design

The harness uses **SQLite** (with foreign keys enabled) for zero-setup relational persistence, structured so it can be migrated to PostgreSQL with minimal changes.

```mermaid
erDiagram
    runs ||--o{ messages : "has"
    runs ||--o{ tool_calls : "executes"
    runs ||--o{ approvals : "requests"
    runs ||--o{ trace_events : "emits"

    runs {
        TEXT run_id PK
        TEXT trace_id
        TEXT objective
        TEXT status
        INTEGER step_count
        INTEGER max_steps
        REAL max_duration_seconds
        REAL elapsed_seconds
        INTEGER consecutive_malformed
        TEXT final_answer
        TEXT error_message
        TEXT pending_approval_id
        TEXT created_at
        TEXT updated_at
    }

    messages {
        INTEGER id PK
        TEXT run_id FK
        INTEGER step
        TEXT role
        TEXT content
        TEXT tool_name
        TEXT metadata_json
        TEXT created_at
    }

    tool_calls {
        TEXT id PK
        TEXT run_id FK
        INTEGER step
        TEXT tool_name
        TEXT arguments_json
        TEXT status
        INTEGER attempts
        REAL duration_ms
        TEXT output_json
        TEXT error
        TEXT created_at
    }

    approvals {
        TEXT id PK
        TEXT run_id FK
        INTEGER step
        TEXT tool_name
        TEXT arguments_json
        TEXT rationale
        TEXT status
        TEXT decision_by
        TEXT decision_comment
        TEXT created_at
        TEXT decided_at
    }

    trace_events {
        TEXT id PK
        TEXT trace_id
        TEXT run_id FK
        INTEGER step
        TEXT event_type
        REAL duration_ms
        TEXT payload_json
        TEXT timestamp
    }

    incidents {
        TEXT incident_id PK
        TEXT title
        TEXT description
        TEXT severity
        TEXT status
        TEXT created_at
    }
```

### Table Purposes
- **`runs`**: Top-level execution state, budgets, status, and pointer to any active `pending_approval_id`.
- **`messages`**: Ordered conversation and tool observation log used to reconstruct LLM context on resume.
- **`tool_calls`**: Immutable audit trail of every tool call attempt, retry count, latency, validated output, or error.
- **`approvals`**: Audit trail of human-in-the-loop approval requests, operator identity, decision, comment, and timestamps.
- **`trace_events`**: Structured observability events (`run_started`, `llm_decision`, `llm_malformed_response`, `tool_retry`, `tool_executed`, `approval_requested`, `approval_resolved`, `limit_exceeded`, `run_completed`) mirrored to per-run JSONL files in `logs/traces/<run_id>.jsonl`.
- **`incidents`**: Mock external incident system table populated only after an approved `create_incident` call.

---

## 3. Technology Stack

| Layer | Technology | Rationale |
|---|---|---|
| Language | Python 3.11+ | Standard ecosystem for AI/Agent systems; native `asyncio` timeouts and strong typing. |
| API Server | FastAPI + Uvicorn | Async-native REST API, automatic OpenAPI/Swagger docs, seamless Pydantic integration. |
| Validation & Config | Pydantic v2 + `pydantic-settings` | Strict input/output schema validation (`extra="forbid"`) and typed env-var configuration. |
| CLI | Typer + Rich | Ergonomic CLI with structured approval panels, trace tables, and non-interactive CI flags. |
| Persistence | SQLite (`sqlite3`) | Zero-infrastructure relational ACID storage with foreign keys; easily swappable for PostgreSQL. |
| HTTP Client | `httpx` | Async HTTP client for OpenAI-compatible LLM endpoints with configurable timeouts. |
| Testing | `pytest` + `pytest-asyncio` + FastAPI `TestClient` | Deterministic unit & integration testing of async timeouts, retries, limits, and HITL flows. |

---

## 4. Environment Variables

All settings are prefixed with `OPS_HARNESS_` (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `OPS_HARNESS_LLM_PROVIDER` | `mock` | `mock` (deterministic local simulator) or `openai` (OpenAI-compatible API). |
| `OPS_HARNESS_OPENAI_API_KEY` | *(empty)* | API key when `LLM_PROVIDER=openai`. |
| `OPS_HARNESS_OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL for OpenAI-compatible endpoints. |
| `OPS_HARNESS_OPENAI_MODEL` | `gpt-4o-mini` | Model identifier for real LLM mode. |
| `OPS_HARNESS_LLM_TIMEOUT_SECONDS` | `30.0` | Per-turn LLM HTTP timeout in seconds. |
| `OPS_HARNESS_MAX_STEPS` | `8` | Maximum reasoning/tool steps per run. |
| `OPS_HARNESS_MAX_DURATION_SECONDS` | `60.0` | Maximum cumulative execution wall-clock budget per run. |
| `OPS_HARNESS_MAX_CONSECUTIVE_MALFORMED` | `3` | Consecutive invalid LLM JSON turns allowed before failing the run. |
| `OPS_HARNESS_MAX_IDENTICAL_CALLS` | `2` | Maximum repeated identical `(tool, args)` calls before halting loop. |
| `OPS_HARNESS_TOOL_TIMEOUT_SECONDS` | `5.0` | Default per-attempt tool execution timeout. |
| `OPS_HARNESS_TOOL_MAX_RETRIES` | `2` | Max retries for retryable tools on timeout or transient error. |
| `OPS_HARNESS_TOOL_RETRY_BASE_DELAY_SECONDS` | `0.2` | Base delay for exponential backoff (`base * 2^(attempt-1)`). |
| `OPS_HARNESS_DATABASE_PATH` | `./data/ops_harness.db` | SQLite database file path. |
| `OPS_HARNESS_TRACE_DIR` | `./logs/traces` | Directory for per-run JSONL trace files. |
| `OPS_HARNESS_KNOWLEDGE_BASE_PATH` | `./data/knowledge_base.json` | Mock internal documentation dataset path. |
| `OPS_HARNESS_SERVICES_DATA_PATH` | `./data/services.json` | Mock service status dataset path. |
| `OPS_HARNESS_API_HOST` | `0.0.0.0` | FastAPI bind host. |
| `OPS_HARNESS_API_PORT` | `8000` | FastAPI bind port. |
| `OPS_HARNESS_LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

---

## 5. Postman Collection & Mock Dataset

- **Postman Collection**: `postman/ops_agent_harness.postman_collection.json` + `postman/local.postman_environment.json`. Covers health check, tool discovery, read-only run, outage run pausing for approval, approve/reject endpoints, state inspection, trace retrieval, and incident listing.
- **Mock Dataset** (`data/`):
  - `data/knowledge_base.json`: 8 realistic SRE runbooks and incident severity policies.
  - `data/services.json`: 7 mock microservices across healthy, degraded, and outage states with latency, error rate, uptime, and alert telemetry.
  - `data/sample_scenarios.json`: 4 curated evaluation objectives.

---

## 6. Limitations

1. **Single-Node SQLite Persistence**: SQLite is ideal for local evaluation and single-instance deployments, but concurrent multi-worker API deployments require PostgreSQL and optimistic locking on `runs` / `approvals`.
2. **Synchronous HTTP Execution**: `POST /api/v1/runs` executes the loop within the request lifecycle until completion or approval pause. Long-running LLM or tool chains in production should execute asynchronously via a background task queue.
3. **No Authentication / RBAC on Approvals**: The current `decided_by` field is self-reported by the caller rather than verified via OAuth2/JWT identity and role-based access control.
4. **Keyword-Only Knowledge Base Search**: `search_knowledge_base` uses lexical token matching rather than hybrid BM25 + vector semantic search.
5. **Single Tool Call per Turn**: The `LLMDecision` schema executes one tool per step sequentially; parallel read-only tool calls (e.g., querying multiple services simultaneously) are not yet batched.

---

## 7. Proposed Future Improvements

1. **PostgreSQL + Async Worker Queue (Celery / Temporal / Arq)**: Decouple run execution from HTTP request lifecycles, enabling SSE/WebSocket streaming of step-by-step progress and horizontal scaling.
2. **OpenTelemetry (OTel) Integration**: Export `TraceEvent` spans directly to OTLP collectors (Jaeger, Datadog, Langfuse, Phoenix) with token usage and cost accounting per run.
3. **Idempotency Keys & Compensating Actions**: Attach deterministic idempotency keys (`run_id:step:tool_name`) to external mutating calls like `create_incident`, enabling safe retries even on network timeouts.
4. **RBAC & Approval Expiry / Escalation**: Enforce authenticated operator roles (e.g., only `oncall-sre` can approve `SEV1` incidents), add TTL expiration to pending approvals, and integrate Slack/PagerDuty interactive approval webhooks.
5. **Parallel Read-Only Tool Execution & Policy Engine**: Allow the LLM to batch independent read-only tool calls concurrently, and externalize approval/safety rules into a declarative policy engine (e.g., OPA/Rego) supporting argument-level rules (e.g., auto-approve `SEV4`, require approval for `SEV1`/`SEV2`).
6. **Hybrid RAG & Prompt-Injection Defenses**: Upgrade `search_knowledge_base` to hybrid vector+BM25 retrieval and sanitize untrusted tool outputs to mitigate indirect prompt injection.
