"""Shared bounded HTTP helpers for LiteLLM Proxy clients (internal module)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping

import httpx

from assistant.core import JsonValue


class GatewayHTTPError(RuntimeError):
    """Sanitized gateway HTTP failure. Never contains credentials or raw bodies."""

    def __init__(self, message: str, *, status_code: int | None = None, code: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def build_http_client(
    *,
    api_key: str,
    timeout_s: float,
    transport: httpx.AsyncBaseTransport | None,
) -> httpx.AsyncClient:
    """HTTP client without env proxies, redirects or automatic retries."""

    return httpx.AsyncClient(
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        timeout=httpx.Timeout(timeout_s),
        follow_redirects=False,
        trust_env=False,
        transport=(
            transport
            if transport is not None
            else httpx.AsyncHTTPTransport(retries=0, trust_env=False)
        ),
    )


def _error_code(body: bytes) -> str:
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return ""
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error")
    if isinstance(error, dict):
        # LiteLLM puts the HTTP status into "code" and the reason into "type".
        for key in ("type", "code"):
            value = error.get(key)
            if isinstance(value, str) and value and not value.isdigit() and len(value) <= 64:
                return value
    return ""


async def request_json(
    http: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    timeout_s: float,
    max_response_bytes: int,
    operation: str,
    json_body: Mapping[str, JsonValue] | None = None,
    params: Mapping[str, str] | None = None,
) -> object:
    """Perform one bounded request and return decoded JSON.

    Raw httpx exceptions are not chained: their text may include URLs with secrets.
    """

    if http.is_closed:
        raise GatewayHTTPError(f"{operation}: client is closed.")
    problem: GatewayHTTPError | None = None
    body = bytearray()
    status = 0
    try:
        async with asyncio.timeout(timeout_s):
            async with http.stream(
                method,
                url,
                json=dict(json_body) if json_body is not None else None,
                params=dict(params) if params is not None else None,
            ) as response:
                status = response.status_code
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    if len(body) + len(chunk) > max_response_bytes:
                        raise GatewayHTTPError(f"{operation}: response exceeds its size limit.")
                    body.extend(chunk)
    except (TimeoutError, httpx.TimeoutException):
        problem = GatewayHTTPError(f"{operation}: request timed out.", code="timeout")
    except httpx.HTTPError:
        problem = GatewayHTTPError(f"{operation}: request failed.", code="unavailable")
    if problem is not None:
        raise problem

    if not 200 <= status < 300:
        code = _error_code(bytes(body))
        raise GatewayHTTPError(
            f"{operation}: request was rejected (HTTP {status}).",
            status_code=status,
            code=code,
        )
    try:
        return json.loads(bytes(body))
    except (ValueError, RecursionError):
        raise GatewayHTTPError(f"{operation}: response is not valid JSON.") from None
