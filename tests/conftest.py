"""Shared pytest fixtures for isolated test runs."""

from __future__ import annotations

from pathlib import Path

import pytest

from ops_harness.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Isolated Settings using temporary SQLite DB and trace directory."""
    return Settings(
        llm_provider="mock",
        database_path=tmp_path / "test_ops.db",
        trace_dir=tmp_path / "traces",
        knowledge_base_path=PROJECT_ROOT / "data" / "knowledge_base.json",
        services_data_path=PROJECT_ROOT / "data" / "services.json",
        max_steps=8,
        max_duration_seconds=30.0,
        max_consecutive_malformed=3,
        max_identical_calls=2,
        tool_timeout_seconds=1.0,
        tool_max_retries=2,
        tool_retry_base_delay_seconds=0.01,
    )
