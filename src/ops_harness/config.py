"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Operations Agent Harness."""

    model_config = SettingsConfigDict(
        env_prefix="OPS_HARNESS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_provider: Literal["mock", "openai"] = "mock"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)

    # Agent loop limits
    max_steps: int = Field(default=8, ge=1, le=50)
    max_duration_seconds: float = Field(default=60.0, gt=0)
    max_consecutive_malformed: int = Field(default=3, ge=1, le=10)
    max_identical_calls: int = Field(default=2, ge=1, le=10)

    # Tool execution & retry settings
    tool_timeout_seconds: float = Field(default=5.0, gt=0)
    tool_max_retries: int = Field(default=2, ge=0, le=5)
    tool_retry_base_delay_seconds: float = Field(default=0.2, ge=0.0)

    # Persistence & dataset paths
    database_path: Path = Path("./data/ops_harness.db")
    trace_dir: Path = Path("./logs/traces")
    knowledge_base_path: Path = Path("./data/knowledge_base.json")
    services_data_path: Path = Path("./data/services.json")

    # API server settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
