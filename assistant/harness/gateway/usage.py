"""Read-only access to LiteLLM Proxy spend logs and token/cost accounting."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import cast

import httpx

from .config import SpendLogsConfig


class SpendLogsError(RuntimeError):
    """Sanitized spend-log retrieval failure."""


def _optional_nonnegative_int(
    value: object,
    field: str,
) -> int | None:
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid {field} in spend log.")

    return value


def _optional_text(
    value: object,
    field: str,
) -> str | None:
    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError(f"Invalid {field} in spend log.")

    return value


@dataclass(frozen=True, slots=True)
class SpendLogQuery:
    start_date: datetime
    end_date: datetime
    page: int = 1
    page_size: int = 100

    def __post_init__(self) -> None:
        if (
            self.start_date.tzinfo is None
            or self.end_date.tzinfo is None
            or self.start_date.utcoffset() is None
            or self.end_date.utcoffset() is None
        ):
            raise ValueError("Spend log date range must include timezone information.")

        if self.start_date >= self.end_date:
            raise ValueError("Spend log start_date must be earlier than end_date.")

        if isinstance(self.page, bool) or not isinstance(self.page, int) or self.page < 1:
            raise ValueError("Spend log page must be a positive integer.")

        if (
            isinstance(self.page_size, bool)
            or not isinstance(self.page_size, int)
            or not 1 <= self.page_size <= 1000
        ):
            raise ValueError("Spend log page_size must be between 1 and 1000.")


@dataclass(frozen=True, slots=True)
class SpendLog:
    request_id: str | None
    model: str | None
    start_time: str | None
    end_time: str | None
    spend_usd: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    user_id: str | None
    api_key_alias: str | None
    status: str | None

    @classmethod
    def from_api(cls, value: object) -> SpendLog:
        if not isinstance(value, dict):
            raise ValueError("Invalid spend log record.")

        item = cast("dict[str, object]", value)

        spend = item.get("spend")

        if isinstance(spend, bool) or not isinstance(spend, (int, float)):
            raise ValueError("Invalid spend amount in spend log.")

        spend_value = float(spend)

        if not isfinite(spend_value) or spend_value < 0:
            raise ValueError("Invalid spend amount in spend log.")

        metadata = item.get("metadata")
        alias: object = None

        if isinstance(metadata, dict):
            alias = cast(
                "dict[str, object]",
                metadata,
            ).get("user_api_key_alias")

        return cls(
            request_id=_optional_text(
                item.get("request_id"),
                "request_id",
            ),
            model=_optional_text(
                item.get("model"),
                "model",
            ),
            start_time=_optional_text(
                item.get("startTime"),
                "startTime",
            ),
            end_time=_optional_text(
                item.get("endTime"),
                "endTime",
            ),
            spend_usd=spend_value,
            input_tokens=_optional_nonnegative_int(
                item.get("prompt_tokens"),
                "prompt_tokens",
            ),
            output_tokens=_optional_nonnegative_int(
                item.get("completion_tokens"),
                "completion_tokens",
            ),
            total_tokens=_optional_nonnegative_int(
                item.get("total_tokens"),
                "total_tokens",
            ),
            user_id=_optional_text(
                item.get("user"),
                "user",
            ),
            api_key_alias=_optional_text(
                alias,
                "user_api_key_alias",
            ),
            status=_optional_text(
                item.get("status"),
                "status",
            ),
        )


@dataclass(frozen=True, slots=True)
class SpendLogPage:
    records: tuple[SpendLog, ...]
    total: int | None
    page: int
    page_size: int


class SpendLogsClient:
    """Bounded, read-only client for the LiteLLM spend logs API."""

    def __init__(
        self,
        config: SpendLogsConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config

        self._http = httpx.AsyncClient(
            headers={
                "Accept": "application/json",
                "Authorization": (f"Bearer {config.admin_api_key}"),
            },
            timeout=httpx.Timeout(config.timeout_s),
            follow_redirects=False,
            trust_env=False,
            transport=(
                transport
                if transport is not None
                else httpx.AsyncHTTPTransport(
                    retries=0,
                    trust_env=False,
                )
            ),
        )

    async def __aenter__(self) -> SpendLogsClient:
        if self._http.is_closed:
            raise RuntimeError("Spend logs client is closed.")
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def list_logs(
        self,
        query: SpendLogQuery,
    ) -> SpendLogPage:
        if self._http.is_closed:
            raise SpendLogsError("Spend logs client is closed.")

        params = {
            "start_date": query.start_date.isoformat(
                sep=" ",
                timespec="seconds",
            ),
            "end_date": query.end_date.isoformat(
                sep=" ",
                timespec="seconds",
            ),
            "page": str(query.page),
            "page_size": str(query.page_size),
        }

        try:
            async with asyncio.timeout(self._config.timeout_s):
                async with self._http.stream(
                    "GET",
                    f"{self._config.base_url}/spend/logs/v2",
                    params=params,
                ) as response:
                    body = bytearray()

                    async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                        if len(body) + len(chunk) > self._config.max_response_bytes:
                            raise SpendLogsError("Spend logs response exceeds its size limit.")

                        body.extend(chunk)

        except (TimeoutError, httpx.TimeoutException):
            raise SpendLogsError("Spend logs request timed out.") from None

        except httpx.HTTPError:
            raise SpendLogsError("Spend logs request failed.") from None

        if not 200 <= response.status_code < 300:
            raise SpendLogsError(f"Spend logs request was rejected (HTTP {response.status_code}).")

        try:
            payload = json.loads(bytes(body))

            if not isinstance(payload, dict):
                raise ValueError

            data = payload.get("data")

            if not isinstance(data, list):
                raise ValueError

            records = tuple(SpendLog.from_api(item) for item in data)

            total = payload.get("total")

            if total is not None and (
                isinstance(total, bool) or not isinstance(total, int) or total < 0
            ):
                raise ValueError

        except (ValueError, TypeError, json.JSONDecodeError):
            raise SpendLogsError("Spend logs response has an invalid format.") from None

        return SpendLogPage(
            records=records,
            total=total,
            page=query.page,
            page_size=query.page_size,
        )
