"""HTTP clients for the websites used by the assistant's native tools."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import cast
from urllib.parse import quote
from uuid import UUID
from zoneinfo import ZoneInfo

import httpx

from assistant.core import JsonValue, Tool, ToolContext, WorkspaceBinding

from .google_calendar import GoogleCalendarClient, GoogleCalendarError
from .tools import (
    Arguments,
    CapabilityError,
    CapabilityTool,
    argument_int,
    argument_text,
    integer_property,
    text_property,
    timestamp,
)

_WEB_SEARCH_REQUEST = re.compile(
    r"^\s*(?:(?:пожалуйста|можешь)[,\s]+)*"
    r"(?:(?:найди|найти|поищи|поискать|проверь|проверить|посмотри|посмотреть)"
    r"\s+(?:(?:информацию|сведения)\s+)?(?:в\s+(?:интернете|сети)|онлайн)"
    r"|погугли|search\s+(?:the\s+web|online))\b",
    re.IGNORECASE,
)


def is_web_search_request(text: str) -> bool:
    return _WEB_SEARCH_REQUEST.match(text) is not None


TSU = "https://intime.tsu.ru/api/web"
TOMSK = ZoneInfo("Asia/Tomsk")
_GITHUB = "https://api.github.com"
_MAX_BODY = 2 * 1024 * 1024


async def request_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: Mapping[str, str | int] | None = None,
    headers: Mapping[str, str] | None = None,
    form: Mapping[str, str] | None = None,
    method: str | None = None,
    json_body: Mapping[str, JsonValue] | None = None,
    timeout_s: float | None = None,
) -> object:
    try:
        async with client.stream(
            method or ("POST" if form is not None else "GET"),
            url,
            params=params,
            headers=headers,
            data=form,
            json=json_body,
            timeout=client.timeout if timeout_s is None else timeout_s,
            follow_redirects=False,
        ) as response:
            if response.status_code in (401, 403):
                raise CapabilityError("service_access_denied", "The service denied access.")
            if response.status_code == 404:
                raise CapabilityError("service_not_found", "The requested resource was not found.")
            if response.status_code == 429:
                raise CapabilityError("service_rate_limit", "The service rate limit was reached.")
            response.raise_for_status()
            raw = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=8192):
                if len(raw) + len(chunk) > _MAX_BODY:
                    raise CapabilityError(
                        "response_too_large", "The service response exceeded its limit."
                    )
                raw.extend(chunk)
        return json.loads(raw)
    except httpx.TimeoutException:
        raise CapabilityError("service_timeout", "The service did not respond in time.") from None
    except httpx.HTTPError:
        raise CapabilityError("service_error", "The service request failed.") from None
    except CapabilityError:
        raise
    except (ValueError, RecursionError):
        raise _invalid_response() from None


def _invalid_response() -> CapabilityError:
    return CapabilityError("invalid_service_response", "The service returned unexpected data.")


def _object(data: object) -> dict[str, object]:
    if not isinstance(data, dict):
        raise _invalid_response()
    return cast(dict[str, object], data)


def _rows(data: object) -> Sequence[object]:
    if not isinstance(data, list):
        raise _invalid_response()
    return cast(list[object], data)


def _text(data: object, limit: int = 300) -> str | None:
    return data[:limit] if isinstance(data, str) else None


def _select(data: object, fields: Mapping[str, str]) -> dict[str, JsonValue]:
    row = _object(data)
    return {
        name: _text(row.get(field), 500 if name == "url" else 300) for name, field in fields.items()
    }


def _repo_path(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}", value):
        raise CapabilityError("invalid_repository", "Use a GitHub repository in owner/name form.")
    if value.split("/")[1] in (".", ".."):
        raise CapabilityError("invalid_repository", "The repository name is invalid.")
    return f"{_GITHUB}/repos/{value}"


@dataclass(frozen=True)
class GoogleCalendar:
    client_id: str = field(repr=False)
    client_secret: str = field(repr=False)
    refresh_token: str = field(repr=False)
    calendar_id: str = "primary"


def external_tools(
    client: httpx.AsyncClient,
    *,
    brave_key: str | None = None,
    searxng_base_url: str | None = None,
    github_token: str | None = None,
    calendar: GoogleCalendar | None = None,
    saved_calendar: GoogleCalendarClient | None = None,
) -> tuple[Tool, ...]:
    github_headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if github_token:
        github_headers["Authorization"] = f"Bearer {github_token}"

    searxng_endpoint = None
    if searxng_base_url:
        try:
            url = httpx.URL(searxng_base_url)
            if (
                url.scheme not in ("http", "https")
                or not url.host
                or url.userinfo
                or url.query
                or url.fragment
            ):
                raise ValueError
            searxng_endpoint = str(url.copy_with(path=f"{url.path.rstrip('/')}/search"))
        except (ValueError, httpx.InvalidURL):
            raise ValueError("SEARXNG_BASE_URL must be an HTTP(S) base URL.") from None

    async def web_search(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        count = argument_int(args, "limit", 5)
        query = argument_text(args, "query")
        if searxng_endpoint is not None:
            body = _object(
                await request_json(
                    client,
                    searxng_endpoint,
                    params={"q": query, "format": "json"},
                    headers={"Accept": "application/json"},
                )
            )
            results = _rows(body.get("results"))
            if not results and _rows(body.get("unresponsive_engines", [])):
                raise CapabilityError(
                    "search_engines_unavailable",
                    "SearXNG returned no results and some search engines failed.",
                )
            snippet_field = "content"
        elif brave_key:
            body = _object(
                await request_json(
                    client,
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query, "count": count},
                    headers={"X-Subscription-Token": brave_key},
                )
            )
            results = _rows(_object(body.get("web", {})).get("results", []))
            snippet_field = "description"
        else:
            raise CapabilityError(
                "service_not_configured", "Set SEARXNG_BASE_URL or BRAVE_SEARCH_API_KEY."
            )
        return {
            "results": [
                _select(row, {"title": "title", "url": "url", "snippet": snippet_field})
                for row in results[:count]
            ]
        }

    async def github_repo(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        data = await request_json(
            client,
            _repo_path(argument_text(args, "repository")),
            headers=github_headers,
        )
        return _select(
            data,
            {
                "repository": "full_name",
                "description": "description",
                "url": "html_url",
                "default_branch": "default_branch",
                "language": "language",
            },
        )

    async def github_items(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        kind = argument_text(args, "kind")
        if kind not in ("issues", "pulls"):
            raise CapabilityError("invalid_arguments", "Choose issues or pulls.")
        repo = _repo_path(argument_text(args, "repository"))
        limit = argument_int(args, "limit", 8)
        rows = _rows(
            await request_json(
                client,
                f"{repo}/{kind}",
                headers=github_headers,
                params={"state": str(args.get("state", "open")), "per_page": 50},
            )
        )
        items: list[JsonValue] = []
        for raw in rows:
            row = _object(raw)
            if kind == "issues" and "pull_request" in row:
                continue
            item = _select(row, {"title": "title", "url": "html_url", "state": "state"})
            number = row.get("number")
            item["number"] = number if isinstance(number, int) else None
            if kind == "pulls":
                head = row.get("head")
                item["head_sha"] = _text(_object(head).get("sha")) if head is not None else None
            items.append(item)
        return {"results": items[:limit], "has_more": len(rows) == 50 or len(items) > limit}

    async def calendar_events(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        if calendar is None and saved_calendar is None:
            raise CapabilityError(
                "service_not_configured",
                "Подключи Google Календарь через assistant.capabilities.google_calendar_auth "
                "и перезапусти CLI.",
            )
        start, end = (timestamp(argument_text(args, key)) for key in ("start", "end"))
        if not timedelta() < end - start <= timedelta(days=93):
            raise CapabilityError("invalid_range", "Provide a calendar range up to 93 days.")
        limit = argument_int(args, "limit", 10)
        if calendar is None:
            assert saved_calendar is not None
            try:
                listing = await saved_calendar.list_events(
                    {"start": start.isoformat(), "end": end.isoformat(), "limit": limit}
                )
            except GoogleCalendarError as exc:
                raise CapabilityError(exc.code, str(exc)) from None
            rows = _rows(listing["events"])
            timezone = _text(listing["time_zone"])
            has_more = bool(listing["next_page_token"])
            url_field = "url"
        else:
            listing = await read_configured_calendar(calendar, start, end, limit)
            rows = _rows(listing.get("items", []))
            timezone = _text(listing.get("timeZone"))
            has_more = bool(listing.get("nextPageToken"))
            url_field = "htmlLink"
        events: list[JsonValue] = []
        for data in rows[:limit]:
            item = _object(data)
            event = _select(item, {"title": "summary", "location": "location", "url": url_field})
            if not event["title"]:
                event["title"] = "(Нет заголовка)"
            for key in ("start", "end"):
                point = _object(item.get(key, {}))
                event[key] = _text(point.get("dateTime", point.get("date")))
            events.append(event)
        return {"events": events, "timezone": timezone, "has_more": has_more}

    async def read_configured_calendar(
        calendar: GoogleCalendar, start: datetime, end: datetime, limit: int
    ) -> dict[str, object]:
        token_result = _object(
            await request_json(
                client,
                "https://oauth2.googleapis.com/token",
                form={
                    "grant_type": "refresh_token",
                    "client_id": calendar.client_id,
                    "client_secret": calendar.client_secret,
                    "refresh_token": calendar.refresh_token,
                },
            )
        )
        access = token_result.get("access_token")
        if (
            not isinstance(access, str)
            or not access.isascii()
            or not all(32 < ord(c) < 127 for c in access)
        ):
            raise _invalid_response()
        path = quote(calendar.calendar_id, safe="")
        return _object(
            await request_json(
                client,
                f"https://www.googleapis.com/calendar/v3/calendars/{path}/events",
                headers={"Authorization": f"Bearer {access}"},
                params={
                    "timeMin": start.isoformat(),
                    "timeMax": end.isoformat(),
                    "maxResults": limit,
                    "singleEvents": "true",
                    "orderBy": "startTime",
                    "fields": "nextPageToken,timeZone,items(summary,start,end,location,htmlLink)",
                },
            )
        )

    faculty_limit = asyncio.Semaphore(6)
    faculty_cache: dict[str, tuple[float, Sequence[object]]] = {}

    async def faculty_groups(faculty_id: str) -> Sequence[object]:
        async with faculty_limit:
            now = asyncio.get_running_loop().time()
            cached = faculty_cache.get(faculty_id)
            if cached is not None and now - cached[0] < 600:
                return cached[1]
            groups = _rows(await request_json(client, f"{TSU}/v1/faculties/{faculty_id}/groups"))
            faculty_cache[faculty_id] = (now, groups)
            return groups

    async def find_exact_groups(code: str) -> dict[str, dict[str, JsonValue]]:
        faculties = _rows(await request_json(client, f"{TSU}/v1/faculties"))
        records = [_object(entry) for entry in faculties]
        results = await asyncio.gather(
            *(faculty_groups(_uuid(_text(row.get("id")) or "")) for row in records),
            return_exceptions=True,
        )
        exact: dict[str, dict[str, JsonValue]] = {}
        for record, rows in zip(records, results, strict=True):
            if isinstance(rows, BaseException):
                raise rows
            for raw in rows:
                row = _object(raw)
                if (_text(row.get("name")) or "").casefold() != code:
                    continue
                group_id = _uuid(_text(row.get("id")) or "")
                exact[group_id] = {
                    "name": _text(row.get("name")),
                    "group_id": group_id,
                    "faculty": _text(record.get("name")),
                }
        return exact

    async def tsu_groups(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        code = argument_text(args, "group").casefold()
        if "faculty" not in args:
            exact = await find_exact_groups(code)
            matches_by_number: list[JsonValue] = list(exact.values())
            return {"groups": matches_by_number[:20]}

        faculties = _rows(await request_json(client, f"{TSU}/v1/faculties"))
        target = argument_text(args, "faculty").casefold()
        matches = [
            row
            for data in faculties
            if (row := _object(data)) and target in (_text(row.get("name")) or "").casefold()
        ]
        if len(matches) != 1:
            return {"faculties": [_text(row.get("name")) for row in matches[:15]], "groups": []}
        faculty_id = _uuid(_text(matches[0].get("id")) or "")
        data = await faculty_groups(faculty_id)
        groups: list[JsonValue] = [
            _select(row, {"name": "name", "group_id": "id"})
            for raw in data
            if (row := _object(raw)) and code in (_text(row.get("name")) or "").casefold()
        ]
        return {"groups": groups[:20]}

    async def tsu_schedule(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        group = argument_text(args, "group")
        start = _date(argument_text(args, "start_date"))
        end = _date(argument_text(args, "end_date")) if "end_date" in args else start
        if not 0 <= (end - start).days <= 6:
            raise CapabilityError(
                "invalid_range", "Give a TSU date range up to seven days inclusive."
            )
        group_id: str | None
        try:
            group_id = str(UUID(group))
        except ValueError:
            group_id = None
        if group_id is None:
            matches = await find_exact_groups(group.casefold())
            if not matches:
                raise CapabilityError("group_not_found", "TSU.InTime did not find that group.")
            if len(matches) > 1:
                raise CapabilityError(
                    "group_ambiguous", "Several groups matched. Ask the user for their faculty."
                )
            group_id = next(iter(matches))

        listing = _object(
            await request_json(
                client,
                f"{TSU}/v2/schedule/week",
                params={
                    "groupIds": group_id,
                    "dateFrom": start.isoformat(),
                    "dateTo": end.isoformat(),
                },
            )
        )
        lessons: list[JsonValue] = []
        found_date = False
        for raw in _rows(listing.get("grid")):
            day = _object(raw)
            day_date = _date(_text(day.get("date")) or "")
            if not start <= day_date <= end:
                continue
            found_date = True
            for row in _rows(day.get("lessons")):
                lesson = _object(row)
                if lesson.get("type") == "EMPTY":
                    continue
                lessons.append(_tsu_lesson(day_date, lesson))
        if not found_date:
            raise CapabilityError(
                "no_schedule_data", "TSU.InTime did not return the requested dates."
            )
        return {
            "source": "https://intime.tsu.ru/",
            "timezone": "Asia/Tomsk",
            "lessons": lessons[:50],
            "has_more": len(lessons) > 50,
        }

    return (
        CapabilityTool(
            "web_search",
            "Search the web for public pages and source URLs.",
            {"query": text_property(400), "limit": integer_property(1, 10)},
            ["query"],
            web_search,
        ),
        CapabilityTool(
            "github_repository",
            "Get GitHub repository information. Use owner/name.",
            {"repository": text_property(140)},
            ["repository"],
            github_repo,
        ),
        CapabilityTool(
            "github_items",
            "List GitHub issues or pull requests. Use owner/name.",
            {
                "repository": text_property(140),
                "kind": {"enum": ["issues", "pulls"]},
                "state": {"enum": ["open", "closed", "all"]},
                "limit": integer_property(1, 12),
            },
            ["repository", "kind"],
            github_items,
        ),
        CapabilityTool(
            "calendar_events",
            "Read personal Google Calendar events, including untitled events. "
            "Use ISO timestamps with offsets.",
            {
                "start": text_property(45),
                "end": text_property(45),
                "limit": integer_property(1, 15),
            },
            ["start", "end"],
            calendar_events,
        ),
        CapabilityTool(
            "tsu_groups",
            "Find a TSU group UUID by exact group number. An optional faculty narrows the search.",
            {"faculty": text_property(120), "group": text_property(30)},
            ["group"],
            tsu_groups,
        ),
        CapabilityTool(
            "tsu_schedule",
            "Read the TSU.InTime timetable for a group and date in Tomsk. "
            "Omit end_date for a single day.",
            {
                "group": {**text_property(36), "description": "Group number or known group UUID."},
                "start_date": {**text_property(10), "description": "Start date, YYYY-MM-DD."},
                "end_date": {**text_property(10), "description": "End date, YYYY-MM-DD."},
            },
            ["group", "start_date"],
            tsu_schedule,
        ),
    )


def _github_auth_headers(token: str) -> dict[str, str]:
    return {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}"}


def github_create_branch_tool(
    client: httpx.AsyncClient,
    repository: str,
    token: str,
    binding: WorkspaceBinding,
    *,
    allow_base: bool = False,
) -> Tool:
    repo = _repo_path(repository)
    headers = _github_auth_headers(token)

    async def execute(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        branch = argument_text(args, "branch")
        endpoint = f"{repo}/git"
        if allow_base and "base" in args:
            base = argument_text(args, "base")
        else:
            metadata = _object(await request_json(client, repo, headers=headers))
            default_branch = metadata.get("default_branch")
            if not isinstance(default_branch, str) or not default_branch:
                raise _invalid_response()
            base = default_branch
        if base in (".", "..") or len(base) > 250:
            raise CapabilityError("invalid_arguments", "Укажи название исходной ветки.")
        source = _object(
            await request_json(
                client, f"{endpoint}/ref/heads/{quote(base, safe='')}", headers=headers
            )
        )
        sha = _object(source.get("object")).get("sha")
        if source.get("ref") != f"refs/heads/{base}" or not isinstance(sha, str):
            raise _invalid_response()
        if re.fullmatch(r"[a-fA-F0-9]{40}", sha) is None:
            raise _invalid_response()
        reference = f"refs/heads/{branch}"
        result = _object(
            await request_json(
                client,
                f"{endpoint}/refs",
                headers=headers,
                method="POST",
                json_body={"ref": reference, "sha": sha},
            )
        )
        if result.get("ref") != reference:
            raise _invalid_response()
        return {
            "repository": repository,
            "branch": branch,
            "base": base,
            "url": f"https://github.com/{repository}/tree/{quote(branch)}",
        }

    properties = {"branch": text_property(120)}
    if allow_base:
        properties["base"] = text_property(250)
    return CapabilityTool(
        "github_create_branch",
        f"Create a branch directly on GitHub in {repository}. "
        "Use the requested branch name. Omit base unless the user names a source branch.",
        properties,
        ["branch"],
        execute,
        binding=binding,
    )


async def github_account_login(client: httpx.AsyncClient, token: str) -> str:
    profile = _object(
        await request_json(client, f"{_GITHUB}/user", headers=_github_auth_headers(token))
    )
    login = profile.get("login")
    if not isinstance(login, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}", login) is None:
        raise _invalid_response()
    return login


def github_account_tools(
    client: httpx.AsyncClient,
    token: str,
    binding: WorkspaceBinding,
    *,
    login: str | None = None,
    full_list: bool = False,
) -> tuple[Tool, ...]:
    async def list_repositories(args: Arguments, _context: ToolContext) -> dict[str, JsonValue]:
        page = argument_int(args, "page", 1)
        all_pages = full_list or args.get("all") is True
        limit = 25 if all_pages else argument_int(args, "limit", 10)
        next_page = None
        repositories: list[JsonValue] = []
        for _ in range(2 if all_pages else 1):
            rows = _rows(
                await request_json(
                    client,
                    f"{_GITHUB}/user/repos",
                    params={
                        "page": page,
                        "per_page": limit,
                        "sort": "full_name" if all_pages else "updated",
                    },
                    headers=_github_auth_headers(token),
                    timeout_s=12 if all_pages else 15,
                )
            )
            for raw in rows[:limit]:
                row = _object(raw)
                fields = {"repository": "full_name", "url": "html_url"}
                if not all_pages:
                    fields["default_branch"] = "default_branch"
                entry = _select(row, fields)
                entry["private"] = row.get("private") is True
                permissions = row.get("permissions")
                if (
                    not all_pages
                    and isinstance(permissions, dict)
                    and isinstance(push := permissions.get("push"), bool)
                ):
                    entry["can_push"] = push
                repositories.append(entry)
            next_page = page + 1 if len(rows) == limit else None
            if next_page is None:
                break
            page = next_page
        result: dict[str, JsonValue] = {
            "repositories": repositories,
            "next_page": next_page,
        }
        if login is not None:
            result["account"] = login
        return result

    account = f" The authenticated account is @{login}." if login else ""
    pagination = (
        "This request lists all repositories. Follow next_page until null."
        if full_list
        else "Set all=true for a full list and follow next_page until null."
    )
    return (
        CapabilityTool(
            "github_my_repositories",
            "List the owner's GitHub repositories via the authenticated account, including private "
            "and shared repositories. No login or token argument is needed. "
            + pagination
            + account,
            {
                "page": integer_property(1, 1000000),
                "limit": integer_property(1, 20),
                "all": {"type": "boolean", "description": "Retrieve the full repository list."},
            },
            [],
            list_repositories,
            binding=binding,
        ),
        github_write_tool(client, None, token, binding),
    )


def github_write_tool(
    client: httpx.AsyncClient, repository: str | None, token: str, binding: WorkspaceBinding
) -> Tool:
    origin = _repo_path(repository) if repository is not None else None
    headers = _github_auth_headers(token)

    async def execute(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        action = argument_text(args, "action")
        repo = origin if origin is not None else _repo_path(argument_text(args, "repository"))
        payload: dict[str, JsonValue]
        if action in ("create_issue", "create_pull"):
            method = "POST"
            payload = {"title": argument_text(args, "title")}
            if "body" in args:
                payload["body"] = argument_text(args, "body")
            endpoint = "issues" if action == "create_issue" else "pulls"
            if action == "create_pull":
                payload["head"] = argument_text(args, "head")
                payload["base"] = argument_text(args, "base")
        else:
            number = args.get("number")
            if type(number) is not int or number < 1:
                raise CapabilityError("invalid_arguments", "Provide a positive issue or PR number.")
            if action == "comment":
                endpoint, method = f"issues/{number}/comments", "POST"
                payload = {"body": argument_text(args, "body")}
            elif action == "merge_pull":
                endpoint, method = f"pulls/{number}/merge", "PUT"
                sha = argument_text(args, "head_sha")
                if re.fullmatch(r"[a-fA-F0-9]{40}", sha) is None:
                    raise CapabilityError("invalid_arguments", "Use the pull request head SHA.")
                payload = {"sha": sha}
            elif action in ("update_issue", "update_pull"):
                kind = "issues" if action == "update_issue" else "pulls"
                endpoint, method = f"{kind}/{number}", "PATCH"
                payload = {
                    key: argument_text(args, key)
                    for key in ("title", "body", "state")
                    if key in args
                }
                if not payload or payload.get("state") not in (None, "open", "closed"):
                    raise CapabilityError(
                        "invalid_arguments", "Provide a title, body, or valid state."
                    )
            else:
                raise CapabilityError("invalid_arguments", "Unknown GitHub action.")

        data = _object(
            await request_json(
                client, f"{repo}/{endpoint}", headers=headers, method=method, json_body=payload
            )
        )
        if action == "merge_pull":
            return {
                "merged": data.get("merged") is True,
                "sha": _text(data.get("sha")),
                "message": _text(data.get("message")),
            }
        result = _select(data, {"title": "title", "url": "html_url", "state": "state"})
        item_number = data.get("number")
        if isinstance(item_number, int):
            result["number"] = item_number
        return result

    scope = (
        "Write to the repository given as owner/name, using the configured GitHub account."
        if origin is None
        else "Write to the selected worktree's GitHub origin."
    )
    return CapabilityTool(
        "github_manage",
        scope + " Create or edit issues and pull requests, comment by number, or merge a PR "
        "with its current head_sha from github_items.",
        {
            "action": {
                "enum": [
                    "create_issue",
                    "update_issue",
                    "comment",
                    "create_pull",
                    "update_pull",
                    "merge_pull",
                ]
            },
            "title": text_property(256),
            "body": text_property(8000),
            "number": integer_property(1, 2147483647),
            "state": {"enum": ["open", "closed"]},
            "head": text_property(160),
            "base": text_property(120),
            "head_sha": text_property(40),
            **({"repository": text_property(140)} if origin is None else {}),
        },
        ["action", "repository"] if origin is None else ["action"],
        execute,
        binding=binding,
    )


def _uuid(value: str) -> str:
    try:
        return str(UUID(value))
    except ValueError:
        raise CapabilityError("invalid_group_id", "Expected a TSU.InTime group UUID.") from None


def _date(value: str) -> date:
    try:
        result = date.fromisoformat(value)
        if result.isoformat() != value or not 2000 <= result.year <= 2099:
            raise ValueError
        return result
    except ValueError:
        raise CapabilityError("invalid_date", "Use a date in YYYY-MM-DD form.") from None


def _tsu_lesson(day: date, lesson: dict[str, object]) -> dict[str, JsonValue]:
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    result = _select(lesson, {"title": "title", "type": "lessonType"})
    for key in ("starts", "ends"):
        seconds = lesson.get(key)
        if not isinstance(seconds, int) or isinstance(seconds, bool) or not 0 <= seconds < 86400:
            raise _invalid_response()
        result[key] = (midnight + timedelta(seconds=seconds)).astimezone(TOMSK).isoformat()
    for key, source_field in (("professor", "fullName"), ("audience", "name")):
        data = lesson.get(key)
        result[key] = _text(_object(data).get(source_field), 140) if data is not None else None
    groups: list[JsonValue] = [
        name
        for row in _rows(lesson.get("groups", []))[:12]
        if (name := _text(_object(row).get("name"), 60))
    ]
    if groups:
        result["groups"] = groups
    return result
