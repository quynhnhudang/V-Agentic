"""
config.py
---------
Centralized, typed application configuration.

All modules import `settings` from here rather than reading os.environ
directly. This keeps configuration single-sourced, validated at startup
(fail-fast on missing/invalid env vars), and easy to mock in tests.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openai", "groq", "ollama"]
StructuredOutputMethod = Literal["json_schema", "function_calling", "json_mode"]

# OpenAI-compatible endpoint per provider. None means the OpenAI SDK default
# (https://api.openai.com/v1). Override any of these with LLM_BASE_URL.
PROVIDER_BASE_URLS: dict[str, str | None] = {
    "openai": None,
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
}


class Settings(BaseSettings):
    """Strongly typed application settings, loaded from environment / .env."""

    # LLM. Every provider is reached through its OpenAI-compatible API via
    # ChatOpenAI, so OPENAI_API_KEY / OPENAI_MODEL apply to whichever
    # provider is selected (e.g. a Groq key and a Groq model name).
    llm_provider: LLMProvider = "groq"
    llm_base_url: str | None = None  # empty/unset -> provider default above
    llm_structured_output_method: StructuredOutputMethod = "json_schema"
    openai_api_key: str = "sk-placeholder"
    openai_model: str = "openai/gpt-oss-120b"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "change-me-please"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_cache_ttl_seconds: int = 3600

    # Gateway
    gateway_host: str = "0.0.0.0"
    gateway_port: int = 8000

    # Voice edge. Must be a pretrained openWakeWord model name (alexa,
    # hey_mycroft, hey_jarvis, hey_rhasspy, timer, weather) or a path to a
    # custom-trained .onnx model (see README: "Custom wake word").
    wake_word_model: str = "hey_jarvis"
    whisper_model_size: str = "base.en"
    gateway_dispatch_url: str = "http://localhost:8000/api/v1/dispatch"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


    @property
    def resolved_llm_base_url(self) -> str | None:
        """LLM_BASE_URL if set, otherwise the selected provider's default endpoint."""
        return self.llm_base_url or PROVIDER_BASE_URLS[self.llm_provider]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings singleton so env parsing happens once."""
    return Settings()


settings = get_settings()
