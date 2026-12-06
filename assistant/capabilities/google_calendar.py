"""Google Calendar REST client and native tools for the owner's primary calendar."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from assistant.core import JsonValue, OperationError, Tool, ToolContext, ToolDefinition, ToolResult
from assistant.core.tools import ToolRegistry

from .google_calendar_auth import (
    CalendarOAuth,
    GoogleCalendarError,
    calendar_token_file,
    load_calendar_authorization,
)

__all__ = [
    "CalendarEventDraft",
    "GoogleCalendarClient",
    "GoogleCalendarError",
    "calendar_draft_tool",
    "calendar_event_preview",
    "open_calendar",
    "register_calendar_tools",
]

_EVENTS_URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
_LIST_FIELDS = "timeZone,nextPageToken,items(id,summary,start,end,location,htmlLink)"
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_DATE_TIME = re.compile(
    _DATE.pattern
    + r"T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
_UNKNOWN_PUBLICATION = "Google не подтвердил создание события. Проверьте календарь перед повтором."


def _json_object(body: bytes) -> dict[str, object] | None:
    try:
        data: object = json.loads(body)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _calendar_api_disabled(body: bytes) -> bool:
    data = _json_object(body)
    error = data.get("error") if data is not None else None
    if not isinstance(error, dict):
        return False
    for key in ("errors", "details"):
        entries = error.get(key)
        if isinstance(entries, list) and any(
            isinstance(entry, dict)
            and entry.get("reason") in ("SERVICE_DISABLED", "accessNotConfigured")
            for entry in entries
        ):
            return True
    return False


def _timestamp(value: str) -> datetime:
    if _DATE_TIME.fullmatch(value):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    raise GoogleCalendarError(
        "calendar_invalid_time",
        "Укажите дату и время по RFC 3339 со смещением, например 2026-12-07T10:00:00+07:00.",
    )


def _event_times(start: str, end: str, time_zone: str) -> tuple[dict[str, str], dict[str, str]]:
    try:
        if _DATE.fullmatch(start) and _DATE.fullmatch(end) and not time_zone:
            if date.fromisoformat(start) < date.fromisoformat(end):
                return {"date": start}, {"date": end}
        else:
            start_time, end_time = _timestamp(start), _timestamp(end)
            if start_time < end_time:
                zone_field = {}
                if time_zone:
                    zone = ZoneInfo(time_zone)
                    if any(
                        value.astimezone(zone).utcoffset() != value.utcoffset()
                        for value in (start_time, end_time)
                    ):
                        raise GoogleCalendarError(
                            "calendar_invalid_time",
                            "Смещение времени не совпадает с часовым поясом.",
                        )
                    zone_field["timeZone"] = time_zone
                return {"dateTime": start, **zone_field}, {"dateTime": end, **zone_field}
    except (ValueError, ZoneInfoNotFoundError, OverflowError):
        raise GoogleCalendarError(
            "calendar_invalid_time", "Некорректная дата или часовой пояс."
        ) from None
    raise GoogleCalendarError("calendar_invalid_time", "Окончание должно быть позже начала.")


@dataclass(frozen=True, slots=True)
class CalendarEventDraft:
    summary: str
    start: str
    end: str
    description: str = ""
    location: str = ""
    time_zone: str = ""

    def __post_init__(self) -> None:
        if not self.summary.strip() or any(char in self.summary for char in "\r\n"):
            raise GoogleCalendarError("calendar_invalid_summary", "Укажите название в одну строку.")
        _event_times(self.start, self.end, self.time_zone)


class GoogleCalendarClient:
    def __init__(self, http: httpx.AsyncClient, oauth: CalendarOAuth) -> None:
        self._http = http
        self._oauth = oauth

    async def _send(
        self,
        method: str,
        token: str,
        params: dict[str, str],
        payload: dict[str, object] | None,
    ) -> tuple[int, bytes]:
        writing = method == "POST"
        status = 0
        try:
            async with self._http.stream(
                method,
                _EVENTS_URL,
                headers={"Authorization": f"Bearer {token}"},
                params=params,
                json=payload,
                follow_redirects=False,
            ) as response:
                status = response.status_code
                if status not in {200, 201, 403}:
                    return status, b""
                body = bytearray()
                limit = 16_384 if status == 403 else 512_000
                async for chunk in response.aiter_bytes(chunk_size=4096):
                    body.extend(chunk)
                    if len(body) > limit:
                        if status == 403:
                            return status, b""
                        if writing:
                            raise GoogleCalendarError(
                                "calendar_publish_unknown", _UNKNOWN_PUBLICATION
                            )
                        raise GoogleCalendarError(
                            "calendar_response_too_large", "Ответ Google Календаря слишком велик."
                        )
                return status, bytes(body)
        except httpx.RequestError:
            if status == 403:
                return status, b""
            if writing:
                raise GoogleCalendarError(
                    "calendar_publish_unknown", _UNKNOWN_PUBLICATION
                ) from None
            raise GoogleCalendarError(
                "calendar_unavailable", "Не удалось связаться с Google Календарём."
            ) from None

    async def _request(
        self,
        method: str,
        params: dict[str, str],
        payload: dict[str, object] | None = None,
    ) -> dict[str, object]:
        writing = method == "POST"
        token = await self._oauth.access_token()
        status, body = await self._send(method, token, params, payload)
        if status == 401:
            token = await self._oauth.access_token(rejected=token)
            status, body = await self._send(method, token, params, payload)
        if status == 403 and _calendar_api_disabled(body):
            raise GoogleCalendarError(
                "calendar_api_disabled",
                "Включите Google Calendar API в проекте Google Cloud, где создан OAuth-клиент.",
            )
        if status in {401, 403}:
            raise GoogleCalendarError(
                "calendar_access_error",
                "Google ограничил доступ. Проверьте авторизацию и включён ли Google Calendar API.",
            )
        if status == 429:
            raise GoogleCalendarError("calendar_rate_limit", "Достигнут лимит запросов календаря.")
        if writing and status >= 500:
            raise GoogleCalendarError("calendar_publish_unknown", _UNKNOWN_PUBLICATION)
        if status not in {200, 201}:
            raise GoogleCalendarError(
                "calendar_http_error", f"Google Календарь вернул HTTP {status}."
            )
        data = _json_object(body)
        if data is None:
            if writing:
                raise GoogleCalendarError("calendar_publish_unknown", _UNKNOWN_PUBLICATION)
            raise GoogleCalendarError(
                "calendar_bad_response", "Google Календарь вернул неожиданный ответ."
            )
        return data

    async def check(self) -> None:
        await self._request("GET", {"fields": "kind", "maxResults": "1"})

    async def list_events(self, arguments: Mapping[str, JsonValue]) -> dict[str, object]:
        now = datetime.now(UTC).replace(microsecond=0)
        start = _timestamp(str(arguments["start"])) if "start" in arguments else now
        try:
            end = (
                _timestamp(str(arguments["end"]))
                if "end" in arguments
                else start + timedelta(days=7)
            )
            if end <= start:
                raise GoogleCalendarError(
                    "calendar_invalid_time", "Конец периода должен быть позже начала."
                )
        except OverflowError:
            raise GoogleCalendarError(
                "calendar_invalid_time", "Некорректный диапазон дат."
            ) from None
        limit = int(cast("int", arguments.get("limit", 10)))
        params = {
            "timeMin": start.isoformat(),
            "timeMax": end.isoformat(),
            "maxResults": str(limit),
            "orderBy": "startTime",
            "singleEvents": "true",
            "fields": _LIST_FIELDS,
        }
        if "page_token" in arguments:
            params["pageToken"] = str(arguments["page_token"])
        data = await self._request("GET", params)
        items = data.get("items", [])
        if not isinstance(items, list):
            raise GoogleCalendarError(
                "calendar_bad_response", "Google вернул неожиданный список событий."
            )
        return {
            "time_zone": data.get("timeZone"),
            "events": [_event_summary(item) for item in items[:limit]],
            "next_page_token": data.get("nextPageToken"),
        }

    async def publish(self, draft: CalendarEventDraft) -> str:
        start, end = _event_times(draft.start, draft.end, draft.time_zone)
        payload: dict[str, object] = {"summary": draft.summary, "start": start, "end": end}
        if draft.description:
            payload["description"] = draft.description
        if draft.location:
            payload["location"] = draft.location
        data = await self._request("POST", {"fields": "htmlLink"}, payload)
        link = _calendar_link(data.get("htmlLink"))
        if link is None:
            raise GoogleCalendarError(
                "calendar_no_event_link", "Google создал событие, но не вернул ссылку."
            )
        return link


def _calendar_link(value: object) -> str | None:
    if not isinstance(value, str) or any(char.isspace() for char in value):
        return None
    try:
        link = urlsplit(value)
        if (
            link.scheme == "https"
            and link.netloc in {"www.google.com", "calendar.google.com"}
            and link.path.startswith("/calendar/")
        ):
            return value
    except ValueError:
        pass
    return None


def _event_summary(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise GoogleCalendarError("calendar_bad_response", "Google вернул неожиданное событие.")
    event: dict[str, object] = {}
    for key in ("id", "summary", "location"):
        text = value.get(key)
        if isinstance(text, str):
            event[key] = text[:512]
    for key in ("start", "end"):
        boundary = value.get(key)
        if not isinstance(boundary, dict):
            continue
        event[key] = {
            field: boundary[field]
            for field in ("date", "dateTime", "timeZone")
            if isinstance(boundary.get(field), str)
        }
    if link := _calendar_link(value.get("htmlLink")):
        event["url"] = link
    return event


@dataclass(frozen=True, slots=True)
class _CalendarTool:
    definition: ToolDefinition
    call: Callable[[Mapping[str, JsonValue]], Awaitable[dict[str, object]]]
    workspace_binding = None

    async def execute(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        try:
            data = await self.call(arguments)
        except GoogleCalendarError as exc:
            return ToolResult(context.tool_call_id, False, error=OperationError(exc.code, str(exc)))
        return ToolResult(context.tool_call_id, True, json.dumps(data, ensure_ascii=False))


def _definition(
    name: str,
    description: str,
    fields: dict[str, JsonValue],
    required: tuple[str, ...] = (),
) -> ToolDefinition:
    return ToolDefinition(
        name,
        description,
        {
            "type": "object",
            "properties": fields,
            "required": list(required),
            "additionalProperties": False,
        },
    )


def register_calendar_tools(
    registry: ToolRegistry,
    client: GoogleCalendarClient,
    stage: Callable[[CalendarEventDraft], None] | None = None,
) -> tuple[str, ...]:
    date_time: JsonValue = {
        "type": "string",
        "maxLength": 40,
        "description": "RFC 3339 timestamp with an explicit UTC offset.",
    }
    listing = _definition(
        "google_calendar_list_events",
        "List events on the owner's primary Google Calendar. Default range is the next 7 days.",
        {
            "start": date_time,
            "end": date_time,
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            "page_token": {"type": "string", "maxLength": 4096},
        },
    )
    registry.register(_CalendarTool(listing, client.list_events))
    if stage is None:
        return (listing.name,)
    drafting = calendar_draft_tool(stage)
    registry.register(drafting)
    return listing.name, drafting.definition.name


def calendar_draft_tool(stage: Callable[[CalendarEventDraft], None]) -> Tool:
    async def prepare(arguments: Mapping[str, JsonValue]) -> dict[str, object]:
        stage(
            CalendarEventDraft(
                str(arguments["summary"]).strip(),
                str(arguments["start"]),
                str(arguments["end"]),
                str(arguments.get("description", "")),
                str(arguments.get("location", "")),
                str(arguments.get("time_zone", "")),
            )
        )
        return {"status": "awaiting_owner_confirmation"}

    event_time: JsonValue = {
        "type": "string",
        "maxLength": 40,
        "description": (
            "RFC 3339 timestamp with UTC offset, or YYYY-MM-DD for an all-day event. "
            "For an all-day event end is the first day after the event. Omit time_zone."
        ),
    }
    drafting = _definition(
        "google_calendar_draft_event",
        "Prepare an event for the owner's primary calendar. "
        "The owner must confirm before it is saved.",
        {
            "summary": {"type": "string", "minLength": 1, "maxLength": 256},
            "start": event_time,
            "end": event_time,
            "description": {"type": "string", "maxLength": 3000},
            "location": {"type": "string", "maxLength": 300},
            "time_zone": {
                "type": "string",
                "maxLength": 128,
                "description": "Optional IANA time zone for timed events, for example Asia/Tomsk.",
            },
        },
        ("summary", "start", "end"),
    )
    return _CalendarTool(drafting, prepare)


def calendar_event_preview(draft: CalendarEventDraft, code: str) -> str:
    if len(draft.start) == 10:
        last_day = (date.fromisoformat(draft.end) - timedelta(days=1)).isoformat()
        when = (
            f"Весь день {draft.start}"
            if draft.start == last_day
            else f"Весь день с {draft.start} по {last_day}"
        )
    else:
        when = f"Начало {draft.start}\nОкончание {draft.end}"
    lines = [
        "Черновик события в Google Календаре",
        draft.summary,
        when,
        draft.time_zone,
        draft.location,
        draft.description,
        f"Добавить — /calendar_confirm {code}\nОтменить — /calendar_cancel",
    ]
    return "\n\n".join(line for line in lines if line)


@asynccontextmanager
async def open_calendar(
    token_file: Path | None = None,
) -> AsyncIterator[GoogleCalendarClient | None]:
    path = token_file if token_file is not None else calendar_token_file()
    if not await asyncio.to_thread(path.is_file):
        yield None
        return
    authorization = await asyncio.to_thread(load_calendar_authorization, path)
    async with httpx.AsyncClient(timeout=10) as http:
        yield GoogleCalendarClient(http, CalendarOAuth(http, authorization, path))


async def _check() -> None:
    async with open_calendar() as calendar:
        if calendar is None:
            raise GoogleCalendarError(
                "calendar_authorization_required",
                "Сначала подключите Google Календарь через google_calendar_auth.",
            )
        await calendar.check()


def main() -> int:
    try:
        asyncio.run(_check())
    except GoogleCalendarError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("Google Calendar API отвечает, основной календарь доступен.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
