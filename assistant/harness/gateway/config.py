"""Validated runtime configuration for the LiteLLM Proxy client."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite

import httpx

# Provider APIs and model runtimes must only be reached by LiteLLM Proxy itself.
# A client pointed at one of them would bypass budgets, routing and spend logs.
_FORBIDDEN_HOST_SUFFIXES = (
    "api.openai.com",
    "openai.azure.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "api.mistral.ai",
    "api.groq.com",
    "api.deepseek.com",
    "api.together.xyz",
    "api.cohere.ai",
    "api.cohere.com",
    "openrouter.ai",
    "api.x.ai",
    "api.perplexity.ai",
    "bedrock-runtime.amazonaws.com",
)
_FORBIDDEN_PORTS = (11434,)  # Ollama: reachable only from the gateway container.


def is_direct_provider_url(value: str) -> bool:
    """True when the URL points at a model provider instead of the gateway."""

    try:
        url = httpx.URL(value)
    except (TypeError, ValueError, httpx.InvalidURL):
        return False
    host = (url.host or "").lower().rstrip(".")
    if any(host == suffix or host.endswith("." + suffix) for suffix in _FORBIDDEN_HOST_SUFFIXES):
        return True
    return url.port in _FORBIDDEN_PORTS


def _require_gateway_url(value: str, message: str) -> None:
    if is_direct_provider_url(value):
        raise ValueError(message + " Direct provider calls bypassing the gateway are forbidden.")


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    """Connection settings for the LiteLLM inference endpoint."""

    endpoint: str
    model: str
    api_key: str = field(repr=False)
    timeout_s: float = 30.0
    max_response_bytes: int = 4 * 1024 * 1024
    output_limit_field: str = "max_completion_tokens"

    def __post_init__(self) -> None:
        try:
            url = httpx.URL(self.endpoint)
            valid_url = (
                url.scheme in ("http", "https")
                and bool(url.host)
                and not url.userinfo
                and not url.query
                and not url.fragment
                and url.path.rstrip("/") == "/v1/chat/completions"
                and not any(ord(char) < 32 for char in self.endpoint)
            )
        except (TypeError, ValueError, httpx.InvalidURL):
            valid_url = False

        if not valid_url:
            raise ValueError("Gateway endpoint must be an HTTP(S) LiteLLM Chat Completions URL.")
        _require_gateway_url(self.endpoint, "Gateway endpoint is a provider URL.")

        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Gateway model alias must not be blank.")

        if (
            not isinstance(self.api_key, str)
            or not self.api_key
            or not all(32 < ord(char) < 127 for char in self.api_key)
            or self.api_key in self.endpoint
        ):
            raise ValueError("A valid LiteLLM virtual API key is required.")

        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("Gateway timeout must be a finite positive number.")

        if (
            isinstance(self.max_response_bytes, bool)
            or not isinstance(self.max_response_bytes, int)
            or self.max_response_bytes <= 0
        ):
            raise ValueError("Gateway response limit must be a positive integer.")

        if self.output_limit_field not in (
            "max_completion_tokens",
            "max_tokens",
        ):
            raise ValueError("Unsupported gateway output limit field.")

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
    ) -> GatewayConfig:
        """Load gateway settings from environment variables."""

        source = os.environ if env is None else env

        required = (
            "ASSISTANT_LLM_ENDPOINT",
            "ASSISTANT_LLM_MODEL",
            "ASSISTANT_LLM_API_KEY",
        )

        missing = [name for name in required if not source.get(name, "").strip()]

        if missing:
            raise ValueError("Missing required gateway settings: " + ", ".join(missing))

        try:
            timeout_s = float(source.get("ASSISTANT_LLM_TIMEOUT_S", "30"))

            response_limit = int(
                source.get(
                    "ASSISTANT_LLM_MAX_RESPONSE_BYTES",
                    str(4 * 1024 * 1024),
                )
            )
        except (TypeError, ValueError):
            raise ValueError("Gateway timeout or response size setting is invalid.") from None

        return cls(
            endpoint=source["ASSISTANT_LLM_ENDPOINT"].strip(),
            model=source["ASSISTANT_LLM_MODEL"].strip(),
            api_key=source["ASSISTANT_LLM_API_KEY"],
            timeout_s=timeout_s,
            max_response_bytes=response_limit,
            output_limit_field=source.get(
                "ASSISTANT_LLM_OUTPUT_LIMIT_FIELD",
                "max_completion_tokens",
            ),
        )


@dataclass(frozen=True, slots=True)
class SpendLogsConfig:
    """Admin-only LiteLLM configuration: spend logs, virtual keys and budgets.

    Uses the master key. Never pass it to the agent, tools or user channels.
    """

    base_url: str
    admin_api_key: str = field(repr=False)
    timeout_s: float = 15.0
    max_response_bytes: int = 4 * 1024 * 1024

    def __post_init__(self) -> None:
        try:
            url = httpx.URL(self.base_url)

            valid_url = (
                url.scheme in ("http", "https")
                and bool(url.host)
                and not url.userinfo
                and not url.query
                and not url.fragment
                and url.path in ("", "/")
            )
        except (TypeError, ValueError, httpx.InvalidURL):
            valid_url = False

        if not valid_url:
            raise ValueError("Spend logs base URL must be an HTTP(S) proxy origin.")
        _require_gateway_url(self.base_url, "Gateway admin URL is a provider URL.")

        if (
            not isinstance(self.admin_api_key, str)
            or not self.admin_api_key
            or not all(32 < ord(char) < 127 for char in self.admin_api_key)
            or self.admin_api_key in self.base_url
        ):
            raise ValueError("A valid LiteLLM admin API key is required for spend logs.")

        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("Spend logs timeout must be a finite positive number.")

        if (
            isinstance(self.max_response_bytes, bool)
            or not isinstance(self.max_response_bytes, int)
            or self.max_response_bytes <= 0
        ):
            raise ValueError("Spend logs response limit must be a positive integer.")

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
    ) -> SpendLogsConfig:
        source = os.environ if env is None else env

        required = (
            "LITELLM_ADMIN_BASE_URL",
            "LITELLM_MASTER_KEY",
        )

        missing = [name for name in required if not source.get(name, "").strip()]

        if missing:
            raise ValueError("Missing spend logs settings: " + ", ".join(missing))

        return cls(
            base_url=source["LITELLM_ADMIN_BASE_URL"].strip().rstrip("/"),
            admin_api_key=source["LITELLM_MASTER_KEY"],
        )


#: Admin configuration is shared by spend logs, keys and budgets management.
GatewayAdminConfig = SpendLogsConfig


@dataclass(frozen=True, slots=True)
class EmbeddingsConfig:
    """Embeddings are requested only from the gateway ``/v1/embeddings`` endpoint."""

    endpoint: str
    model: str
    api_key: str = field(repr=False)
    dimensions: int
    timeout_s: float = 30.0
    max_batch_size: int = 64
    max_input_chars: int = 8_000
    max_response_bytes: int = 16 * 1024 * 1024

    def __post_init__(self) -> None:
        try:
            url = httpx.URL(self.endpoint)
            valid_url = (
                url.scheme in ("http", "https")
                and bool(url.host)
                and not url.userinfo
                and not url.query
                and not url.fragment
                and url.path.rstrip("/") == "/v1/embeddings"
            )
        except (TypeError, ValueError, httpx.InvalidURL):
            valid_url = False
        if not valid_url:
            raise ValueError("Embeddings endpoint must be an HTTP(S) LiteLLM /v1/embeddings URL.")
        _require_gateway_url(self.endpoint, "Embeddings endpoint is a provider URL.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Embeddings model alias must not be blank.")
        if (
            not isinstance(self.api_key, str)
            or not self.api_key
            or not all(32 < ord(char) < 127 for char in self.api_key)
            or self.api_key in self.endpoint
        ):
            raise ValueError("A valid LiteLLM virtual API key is required for embeddings.")
        for name in ("dimensions", "max_batch_size", "max_input_chars", "max_response_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"Embeddings {name} must be a positive integer.")
        if self.dimensions > 16_000:
            raise ValueError("Embeddings dimensions exceed the pgvector limit.")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("Embeddings timeout must be a finite positive number.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> EmbeddingsConfig:
        """Load settings; the endpoint defaults to the chat endpoint's gateway origin."""

        source = os.environ if env is None else env
        endpoint = source.get("ASSISTANT_EMBEDDING_ENDPOINT", "").strip()
        if not endpoint:
            chat = source.get("ASSISTANT_LLM_ENDPOINT", "").strip()
            if not chat.rstrip("/").endswith("/v1/chat/completions"):
                raise ValueError("Missing embeddings settings: ASSISTANT_EMBEDDING_ENDPOINT")
            endpoint = chat.rstrip("/").removesuffix("/chat/completions") + "/embeddings"
        api_key = source.get("ASSISTANT_EMBEDDING_API_KEY") or source.get(
            "ASSISTANT_LLM_API_KEY", ""
        )
        try:
            dimensions = int(source.get("ASSISTANT_EMBEDDING_DIMENSIONS", "768"))
            timeout_s = float(source.get("ASSISTANT_EMBEDDING_TIMEOUT_S", "30"))
        except (TypeError, ValueError):
            raise ValueError("Embeddings dimensions or timeout setting is invalid.") from None
        return cls(
            endpoint=endpoint,
            model=source.get("ASSISTANT_EMBEDDING_MODEL", "assistant-embedding").strip(),
            api_key=api_key,
            dimensions=dimensions,
            timeout_s=timeout_s,
        )
