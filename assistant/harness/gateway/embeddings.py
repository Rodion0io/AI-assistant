"""Embeddings through LiteLLM Proxy: the only path used by long-term memory."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Protocol, Self, runtime_checkable

import httpx

from assistant.core import TokenUsage

from ._http import GatewayHTTPError, build_http_client, request_json
from .config import EmbeddingsConfig


class EmbeddingsError(RuntimeError):
    """Sanitized embeddings failure."""

    def __init__(self, message: str, *, code: str = "embeddings_failed") -> None:
        super().__init__(message)
        self.code = code


@runtime_checkable
class Embedder(Protocol):
    """Text -> vector dependency of the memory subsystem."""

    @property
    def model(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector of ``dimensions`` floats per input text, in order."""
        ...


class GatewayEmbeddingsClient:
    """Bounded OpenAI-compatible ``/v1/embeddings`` client pointed at the gateway."""

    def __init__(
        self,
        config: EmbeddingsConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._http = build_http_client(
            api_key=config.api_key, timeout_s=config.timeout_s, transport=transport
        )
        self.last_usage: TokenUsage | None = None

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def dimensions(self) -> int:
        return self._config.dimensions

    async def __aenter__(self) -> Self:
        if self._http.is_closed:
            raise RuntimeError("Embeddings client is closed.")
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if isinstance(texts, str):
            raise TypeError("embed() expects a sequence of strings")
        items = list(texts)
        if not items:
            return []
        for text in items:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Embedding inputs must be non-blank strings.")
        vectors: list[list[float]] = []
        size = self._config.max_batch_size
        for start in range(0, len(items), size):
            vectors.extend(await self._embed_batch(items[start : start + size]))
        return vectors

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        limit = self._config.max_input_chars
        inputs: list[str] = [text[:limit] for text in batch]
        try:
            payload = await request_json(
                self._http,
                "POST",
                self._config.endpoint,
                timeout_s=self._config.timeout_s,
                max_response_bytes=self._config.max_response_bytes,
                operation="Embeddings",
                json_body={"model": self._config.model, "input": list(inputs)},
            )
        except GatewayHTTPError as exc:
            code = "embeddings_failed"
            if exc.status_code in (401, 403):
                code = "authentication_error"
            elif exc.status_code == 429:
                code = "rate_limit"
            elif exc.status_code == 402 or "budget" in exc.code:
                code = "budget_exceeded"
            elif exc.code == "timeout":
                code = "embeddings_timeout"
            raise EmbeddingsError(str(exc), code=code) from None
        return self._parse(payload, len(batch))

    def _parse(self, payload: object, expected: int) -> list[list[float]]:
        invalid = EmbeddingsError("Embeddings response has an invalid format.")
        if not isinstance(payload, dict):
            raise invalid
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != expected:
            raise invalid
        result: list[list[float] | None] = [None] * expected
        for position, item in enumerate(data):
            if not isinstance(item, dict):
                raise invalid
            index = item.get("index", position)
            if isinstance(index, bool) or not isinstance(index, int):
                raise invalid
            if not 0 <= index < expected or result[index] is not None:
                raise invalid
            vector = item.get("embedding")
            if not isinstance(vector, list) or len(vector) != self._config.dimensions:
                raise EmbeddingsError(
                    "Embedding dimensions do not match configuration.", code="dimension_mismatch"
                )
            floats: list[float] = []
            for value in vector:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise invalid
                number = float(value)
                if not isfinite(number):
                    raise invalid
                floats.append(number)
            result[index] = floats
        usage = payload.get("usage")
        self.last_usage = None
        if isinstance(usage, dict):
            prompt = usage.get("prompt_tokens")
            total = usage.get("total_tokens")
            if type(prompt) is int and prompt >= 0 and type(total) is int and total >= 0:
                self.last_usage = TokenUsage(prompt, 0, total)
        return [vector for vector in result if vector is not None]
