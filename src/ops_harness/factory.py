"""Dependency wiring factory for the Operations Agent Harness."""

from __future__ import annotations

import logging

from ops_harness.config import Settings, get_settings
from ops_harness.harness import AgentHarness
from ops_harness.llm import LLMProvider, MockOpsLLMProvider, OpenAILLMProvider
from ops_harness.storage import StateStore
from ops_harness.tools import ToolRegistry, build_default_tool_registry
from ops_harness.tracing import ExecutionTracer


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "openai":
        return OpenAILLMProvider(
            api_key=settings.openai_api_key or "",
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return MockOpsLLMProvider()


def build_harness(
    settings: Settings | None = None,
    *,
    llm_override: LLMProvider | None = None,
    registry_override: ToolRegistry | None = None,
) -> tuple[AgentHarness, StateStore, ToolRegistry, ExecutionTracer]:
    cfg = settings or get_settings()
    store = StateStore(cfg.database_path)
    registry = registry_override or build_default_tool_registry(
        store=store,
        kb_path=cfg.knowledge_base_path,
        services_path=cfg.services_data_path,
    )
    tracer = ExecutionTracer(store=store, trace_dir=cfg.trace_dir)
    llm = llm_override or build_llm_provider(cfg)
    harness = AgentHarness(
        settings=cfg,
        store=store,
        registry=registry,
        llm=llm,
        tracer=tracer,
    )
    return harness, store, registry, tracer
