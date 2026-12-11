"""Application configuration using Pydantic Settings v2."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INSECURE_SECRET_MARKERS = ("change-me", "dev-only", "changeme", "secret", "example")


class Settings(BaseSettings):
    """Typed, validated configuration for AxiomDev."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "AxiomDev"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    app_debug: bool = False
    app_host: str = "0.0.0.0"  # noqa: S104
    app_port: int = Field(default=8000, ge=1, le=65535)
    app_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    app_cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )
    max_request_body_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)

    # --- Security & Secrets ---
    jwt_secret_key: str = Field(
        default="dev-only-change-me-jwt-secret-key-min-32-chars",
        min_length=32,
    )
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=30, ge=1, le=1440)
    jwt_refresh_token_expire_days: int = Field(default=14, ge=1, le=90)
    api_key_pepper: str = Field(
        default="dev-only-change-me-api-key-pepper-min-32-chars",
        min_length=32,
    )
    api_key_prefix_live: str = "axm_live_"
    api_key_prefix_test: str = "axm_test_"
    metrics_auth_token: str = Field(
        default="dev-only-change-me-metrics-token",
        min_length=16,
    )
    allow_private_provider_urls: bool = True

    # --- Database ---
    database_url: str = (
        "postgresql+asyncpg://axiomdev:axiomdev_dev_password@localhost:5432/axiomdev"
    )
    database_pool_size: int = Field(default=10, ge=1, le=200)
    database_max_overflow: int = Field(default=20, ge=0, le=200)
    database_echo: bool = False

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"
    rate_limit_fail_closed: bool = True

    # --- Default Rate Limits & Quotas ---
    default_rpm_limit: int = Field(default=60, ge=1)
    default_rph_limit: int = Field(default=1000, ge=1)
    default_rpd_limit: int = Field(default=10000, ge=1)
    default_concurrent_requests_limit: int = Field(default=10, ge=1)
    default_monthly_token_quota: int = Field(default=5_000_000, ge=1)
    default_max_input_tokens: int = Field(default=32_768, ge=1)
    default_max_output_tokens: int = Field(default=4_096, ge=1)

    # --- Inference Providers ---
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_connect_timeout_seconds: float = Field(default=10.0, gt=0.0)
    ollama_request_timeout_seconds: float = Field(default=300.0, gt=0.0)
    vllm_base_url: str = ""
    vllm_api_key: str = ""
    provider_max_retries: int = Field(default=2, ge=0, le=5)

    # --- Scheduler ---
    scheduler_max_concurrent_per_model: int = Field(default=4, ge=1)
    scheduler_max_concurrent_per_gpu: int = Field(default=8, ge=1)
    scheduler_max_queue_size: int = Field(default=100, ge=1)
    scheduler_queue_timeout_seconds: float = Field(default=30.0, gt=0.0)
    scheduler_request_timeout_seconds: float = Field(default=300.0, gt=0.0)

    # --- GPU Monitoring ---
    gpu_monitor_enabled: bool = True
    gpu_poll_interval_seconds: float = Field(default=10.0, ge=1.0)
    gpu_command_timeout_seconds: float = Field(default=3.0, gt=0.1, le=30.0)

    # --- Observability ---
    metrics_enabled: bool = True
    otel_enabled: bool = False
    otel_exporter_otlp_endpoint: str = ""

    @field_validator("app_cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                import json

                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError("APP_CORS_ORIGINS JSON value must be a list of origins.")
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [origin.strip() for origin in raw.split(",") if origin.strip()]
        return value

    @model_validator(mode="after")
    def validate_production_security(self) -> Settings:
        """Fail fast on insecure configuration in staging/production."""
        if self.app_env in {"staging", "production"}:
            if self.app_debug:
                raise ValueError("APP_DEBUG must be false in staging/production.")
            if "*" in self.app_cors_origins:
                raise ValueError("Wildcard CORS origin '*' is forbidden in staging/production.")
            for field_name in ("jwt_secret_key", "api_key_pepper", "metrics_auth_token"):
                secret_value = getattr(self, field_name).lower()
                if any(marker in secret_value for marker in _INSECURE_SECRET_MARKERS):
                    raise ValueError(
                        f"{field_name.upper()} uses an insecure placeholder value in "
                        f"{self.app_env} environment."
                    )
        return self

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
