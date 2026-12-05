"""LiteLLM Proxy administration: virtual keys, per-user budgets, limits and models.

Uses the master key from :class:`GatewayAdminConfig`. This is trusted Harness
code: the agent, tools and user channels never receive the master key, only
virtual keys created here (each with its own budget, model allowlist and limits).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Self, cast

import httpx

from assistant.core import JsonValue

from ._http import GatewayHTTPError, build_http_client, request_json
from .config import GatewayAdminConfig

_DURATION = re.compile(r"^[1-9][0-9]{0,4}(s|m|h|d|mo)$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:@-]{1,128}$")


class GatewayAdminError(RuntimeError):
    """Sanitized administration failure."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _check_identifier(value: str, name: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} must match {_IDENTIFIER.pattern}.")


def _check_budget(value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Budget must be a number of USD.")
    if not isfinite(value) or value < 0:
        raise ValueError("Budget must be a finite nonnegative number of USD.")


def _check_duration(value: str | None, name: str) -> None:
    if value is not None and not _DURATION.fullmatch(value):
        raise ValueError(f"{name} must look like 30s, 15m, 1h, 7d or 1mo.")


def _check_limit(value: int | None, name: str) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class KeySpec:
    """Budget and routing policy of one virtual key (one user or one channel)."""

    alias: str
    user_id: str | None = None
    models: tuple[str, ...] = ()
    max_budget_usd: float | None = None
    budget_duration: str | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    max_parallel_requests: int | None = None
    duration: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_identifier(self.alias, "Key alias")
        if self.user_id is not None:
            _check_identifier(self.user_id, "user_id")
        if not isinstance(self.models, tuple):
            raise ValueError("models must be a tuple of gateway model aliases.")
        for model in self.models:
            _check_identifier(model, "Model alias")
        _check_budget(self.max_budget_usd)
        _check_duration(self.budget_duration, "budget_duration")
        _check_duration(self.duration, "duration")
        _check_limit(self.tpm_limit, "tpm_limit")
        _check_limit(self.rpm_limit, "rpm_limit")
        _check_limit(self.max_parallel_requests, "max_parallel_requests")
        for key, value in self.metadata.items():
            if not isinstance(key, str) or not isinstance(value, str) or len(value) > 256:
                raise ValueError("Key metadata must be short string pairs.")

    def to_payload(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {"key_alias": self.alias}
        optional: dict[str, JsonValue] = {
            "user_id": self.user_id,
            "max_budget": self.max_budget_usd,
            "budget_duration": self.budget_duration,
            "tpm_limit": self.tpm_limit,
            "rpm_limit": self.rpm_limit,
            "max_parallel_requests": self.max_parallel_requests,
            "duration": self.duration,
        }
        payload.update({name: value for name, value in optional.items() if value is not None})
        if self.models:
            payload["models"] = list(self.models)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True, slots=True)
class VirtualKey:
    """Newly generated key. ``key`` is a secret: do not log or persist it in plain text."""

    key: str = field(repr=False)
    alias: str | None
    user_id: str | None
    expires: str | None


@dataclass(frozen=True, slots=True)
class BudgetStatus:
    """Spend against budget for a key or user, as accounted by the gateway."""

    spend_usd: float
    max_budget_usd: float | None
    budget_duration: str | None
    budget_reset_at: str | None
    models: tuple[str, ...]
    blocked: bool
    alias: str | None = None
    user_id: str | None = None

    @property
    def remaining_usd(self) -> float | None:
        if self.max_budget_usd is None:
            return None
        return max(0.0, self.max_budget_usd - self.spend_usd)

    @property
    def exhausted(self) -> bool:
        return self.max_budget_usd is not None and self.spend_usd >= self.max_budget_usd


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _money(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if isfinite(number) and number >= 0 else None


def _budget_from(info: Mapping[str, object]) -> BudgetStatus:
    models = info.get("models")
    return BudgetStatus(
        spend_usd=_money(info.get("spend")) or 0.0,
        max_budget_usd=_money(info.get("max_budget")),
        budget_duration=_text(info.get("budget_duration")),
        budget_reset_at=_text(info.get("budget_reset_at")),
        models=tuple(m for m in models if isinstance(m, str)) if isinstance(models, list) else (),
        blocked=info.get("blocked") is True,
        alias=_text(info.get("key_alias")),
        user_id=_text(info.get("user_id")),
    )


def _object(value: object, message: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise GatewayAdminError(message)
    return cast("dict[str, object]", value)


class GatewayAdminClient:
    """Bounded client of the LiteLLM management API (``/key/*``, ``/user/*``)."""

    def __init__(
        self,
        config: GatewayAdminConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._http = build_http_client(
            api_key=config.admin_api_key, timeout_s=config.timeout_s, transport=transport
        )

    async def __aenter__(self) -> Self:
        if self._http.is_closed:
            raise RuntimeError("Gateway admin client is closed.")
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _call(
        self,
        method: str,
        path: str,
        operation: str,
        *,
        json_body: Mapping[str, JsonValue] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> object:
        try:
            return await request_json(
                self._http,
                method,
                self._config.base_url + path,
                timeout_s=self._config.timeout_s,
                max_response_bytes=self._config.max_response_bytes,
                operation=operation,
                json_body=json_body,
                params=params,
            )
        except GatewayHTTPError as exc:
            raise GatewayAdminError(str(exc), status_code=exc.status_code) from None

    async def health(self) -> bool:
        """Liveliness of the proxy process (does not call models)."""
        try:
            await self._call("GET", "/health/liveliness", "Gateway health")
        except GatewayAdminError:
            return False
        return True

    async def list_models(self) -> tuple[str, ...]:
        """Model aliases configured in the gateway router."""
        payload = _object(await self._call("GET", "/v1/models", "List models"), "Bad models.")
        data = payload.get("data")
        if not isinstance(data, list):
            raise GatewayAdminError("List models: invalid response.")
        return tuple(
            item["id"]
            for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        )

    async def create_user(
        self,
        user_id: str,
        *,
        max_budget_usd: float | None = None,
        budget_duration: str | None = None,
        models: Sequence[str] = (),
    ) -> BudgetStatus:
        """Create (or fail on existing) a gateway user with an overall budget."""
        _check_identifier(user_id, "user_id")
        _check_budget(max_budget_usd)
        _check_duration(budget_duration, "budget_duration")
        body: dict[str, JsonValue] = {"user_id": user_id}
        if max_budget_usd is not None:
            body["max_budget"] = max_budget_usd
        if budget_duration is not None:
            body["budget_duration"] = budget_duration
        if models:
            for model in models:
                _check_identifier(model, "Model alias")
            body["models"] = list(models)
        payload = _object(
            await self._call("POST", "/user/new", "Create user", json_body=body),
            "Create user: invalid response.",
        )
        payload.setdefault("user_id", user_id)
        return _budget_from(payload)

    async def user_budget(self, user_id: str) -> BudgetStatus:
        _check_identifier(user_id, "user_id")
        payload = _object(
            await self._call("GET", "/user/info", "User info", params={"user_id": user_id}),
            "User info: invalid response.",
        )
        info = payload.get("user_info")
        record = dict(info) if isinstance(info, dict) else {}
        record.setdefault("user_id", user_id)
        return _budget_from(cast("Mapping[str, object]", record))

    async def generate_key(self, spec: KeySpec) -> VirtualKey:
        payload = _object(
            await self._call("POST", "/key/generate", "Generate key", json_body=spec.to_payload()),
            "Generate key: invalid response.",
        )
        key = payload.get("key")
        if not isinstance(key, str) or not key:
            raise GatewayAdminError("Generate key: response has no key.")
        return VirtualKey(
            key=key,
            alias=_text(payload.get("key_alias")),
            user_id=_text(payload.get("user_id")),
            expires=_text(payload.get("expires")),
        )

    async def key_budget(self, key: str) -> BudgetStatus:
        """Budget of a virtual key. The key travels in the query, never in logs."""
        payload = _object(
            await self._call("GET", "/key/info", "Key info", params={"key": key}),
            "Key info: invalid response.",
        )
        info = payload.get("info")
        if not isinstance(info, dict):
            raise GatewayAdminError("Key info: invalid response.")
        return _budget_from(cast("Mapping[str, object]", info))

    async def update_key_budget(
        self,
        key: str,
        *,
        max_budget_usd: float | None,
        budget_duration: str | None = None,
    ) -> None:
        _check_budget(max_budget_usd)
        _check_duration(budget_duration, "budget_duration")
        body: dict[str, JsonValue] = {"key": key, "max_budget": max_budget_usd}
        if budget_duration is not None:
            body["budget_duration"] = budget_duration
        await self._call("POST", "/key/update", "Update key", json_body=body)

    async def block_key(self, key: str) -> None:
        await self._call("POST", "/key/block", "Block key", json_body={"key": key})

    async def unblock_key(self, key: str) -> None:
        await self._call("POST", "/key/unblock", "Unblock key", json_body={"key": key})

    async def delete_keys(self, keys: Sequence[str]) -> None:
        if not keys:
            return
        await self._call("POST", "/key/delete", "Delete keys", json_body={"keys": list(keys)})
