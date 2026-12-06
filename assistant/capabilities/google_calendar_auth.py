"""Local Google Calendar authorization for the desktop assistant."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import override
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_TOKEN_URL = "https://oauth2.googleapis.com/token"
_SCOPE = "https://www.googleapis.com/auth/calendar.events.owned"
_TOKEN_FILE_ENV = "ASSISTANT_GOOGLE_CALENDAR_TOKEN_FILE"


class GoogleCalendarError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class _Client:
    client_id: str
    client_secret: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class CalendarAuthorization:
    client: _Client
    refresh_token: str = field(repr=False)


def calendar_token_file() -> Path:
    configured = os.environ.get(_TOKEN_FILE_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    if local_app_data := os.environ.get("LOCALAPPDATA"):
        return Path(local_app_data) / "AI Assistant" / "google-calendar.json"
    state = os.environ.get("XDG_STATE_HOME")
    root = Path(state) if state else Path.home() / ".local" / "state"
    return root / "ai-assistant" / "google-calendar.json"


def _read_json(path: Path) -> dict[str, object]:
    try:
        with path.open(encoding="utf-8-sig") as file:
            data: object = json.loads(file.read(16_385))
    except (OSError, ValueError, RecursionError):
        raise GoogleCalendarError(
            "calendar_credentials_invalid", "Не удалось прочитать настройки OAuth Google."
        ) from None
    if not isinstance(data, dict):
        raise GoogleCalendarError(
            "calendar_credentials_invalid", "Настройки OAuth Google должны быть объектом JSON."
        )
    return data


def _required_string(data: dict[str, object], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise GoogleCalendarError(
            "calendar_credentials_invalid", "В настройках OAuth Google отсутствуют нужные данные."
        )
    return value


def _client_path(path: Path) -> Path:
    if path.is_dir():
        files = sorted(path.glob("client_secret_*.json"))
        if len(files) != 1:
            raise GoogleCalendarError(
                "calendar_credentials_invalid",
                "Укажите файл OAuth-клиента или папку с одним client_secret_*.json.",
            )
        return files[0]
    return path


def _load_client(path: Path) -> _Client:
    data = _read_json(path).get("installed")
    if not isinstance(data, dict):
        raise GoogleCalendarError(
            "calendar_credentials_invalid", "Нужен JSON OAuth-клиента Google типа Desktop app."
        )
    return _Client(_required_string(data, "client_id"), _required_string(data, "client_secret"))


def load_calendar_authorization(path: Path) -> CalendarAuthorization:
    data = _read_json(path)
    return CalendarAuthorization(
        _Client(_required_string(data, "client_id"), _required_string(data, "client_secret")),
        _required_string(data, "refresh_token"),
    )


def save_calendar_authorization(path: Path, authorization: CalendarAuthorization) -> None:
    temporary: Path | None = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, encoding="utf-8", mode="w", delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(
                {
                    "client_id": authorization.client.client_id,
                    "client_secret": authorization.client.client_secret,
                    "refresh_token": authorization.refresh_token,
                },
                file,
            )
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except OSError:
        raise GoogleCalendarError(
            "calendar_credentials_unwritable", "Не удалось сохранить авторизацию Google."
        ) from None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _receive_code(client: _Client, *, open_browser: bool) -> tuple[str, str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
    state = secrets.token_urlsafe(32)
    finished = False
    code = ""

    class Callback(BaseHTTPRequestHandler):
        timeout = 5.0

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            nonlocal code, finished
            status, text = 400, "Не удалось принять ответ Google."
            try:
                target = urlsplit(self.path)
                query = parse_qs(target.query, max_num_fields=16)
                received_state = query.get("state", [""])
                if (
                    target.path == "/"
                    and len(received_state) == 1
                    and secrets.compare_digest(received_state[0].encode("utf-8"), state.encode())
                ):
                    if "error" in query:
                        finished = True
                        text = "Доступ к Google не предоставлен. Вернитесь в PowerShell."
                    elif len(query.get("code", [])) == 1 and query["code"][0]:
                        code, finished = query["code"][0], True
                        status, text = 200, "Ответ Google принят. Вернитесь в PowerShell."
            except ValueError:
                pass
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    try:
        with HTTPServer(("127.0.0.1", 0), Callback) as server:
            redirect = f"http://127.0.0.1:{server.server_port}/"
            params = {
                "client_id": client.client_id,
                "redirect_uri": redirect,
                "response_type": "code",
                "scope": _SCOPE,
                "access_type": "offline",
                "prompt": "consent select_account",
                "state": state,
                "code_challenge": challenge.decode("ascii").rstrip("="),
                "code_challenge_method": "S256",
            }
            url = f"{_AUTH_URL}?{urlencode(params)}"
            print("Откройте ссылку Google в браузере на этом компьютере.", flush=True)
            print(url, flush=True)
            if open_browser:
                webbrowser.open(url)
            deadline = time.monotonic() + 240
            while not finished and (remaining := deadline - time.monotonic()) > 0:
                server.timeout = min(remaining, 1)
                server.handle_request()
    except OSError:
        raise GoogleCalendarError(
            "calendar_callback_unavailable", "Не удалось запустить локальный вход Google."
        ) from None
    if not code:
        message = (
            "Доступ к Google не предоставлен." if finished else "Время ожидания входа истекло."
        )
        raise GoogleCalendarError("calendar_authorization_required", message)
    return code, verifier, redirect


async def _exchange(
    http: httpx.AsyncClient, client: _Client, form: dict[str, str]
) -> dict[str, object]:
    try:
        response = await http.post(
            _TOKEN_URL,
            data={"client_id": client.client_id, "client_secret": client.client_secret, **form},
            follow_redirects=False,
        )
        data: object = response.json()
    except (httpx.RequestError, ValueError, RecursionError):
        raise GoogleCalendarError(
            "calendar_oauth_unavailable", "Не удалось получить авторизацию Google."
        ) from None
    error = data.get("error") if isinstance(data, dict) else None
    if error in ("invalid_grant", "invalid_client"):
        raise GoogleCalendarError(
            "calendar_authorization_required",
            "Авторизация Google истекла. Подключите календарь заново.",
        )
    if response.status_code != 200 or not isinstance(data, dict):
        raise GoogleCalendarError(
            "calendar_oauth_unavailable", "Google отклонил запрос авторизации."
        )
    scope = data.get("scope")
    if isinstance(scope, str) and _SCOPE not in scope.split():
        raise GoogleCalendarError(
            "calendar_authorization_required", "Google не выдал право доступа к событиям."
        )
    return data


class CalendarOAuth:
    def __init__(
        self, http: httpx.AsyncClient, authorization: CalendarAuthorization, token_file: Path
    ) -> None:
        self._http = http
        self._authorization = authorization
        self._token_file = token_file
        self._lock = asyncio.Lock()
        self._token = ""
        self._expires_at = 0.0

    async def access_token(self, *, rejected: str | None = None) -> str:
        async with self._lock:
            if self._token and self._token != rejected and time.monotonic() < self._expires_at:
                return self._token
            authorization = self._authorization
            data = await _exchange(
                self._http,
                authorization.client,
                {"grant_type": "refresh_token", "refresh_token": authorization.refresh_token},
            )
            token, expires = data.get("access_token"), data.get("expires_in")
            if (
                not isinstance(token, str)
                or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", token)
                or type(expires) is not int
                or expires <= 0
            ):
                raise GoogleCalendarError(
                    "calendar_oauth_unavailable", "Google вернул неожиданный ответ авторизации."
                )
            refresh = data.get("refresh_token")
            if isinstance(refresh, str) and refresh and refresh != authorization.refresh_token:
                authorization = CalendarAuthorization(authorization.client, refresh)
                await asyncio.to_thread(
                    save_calendar_authorization, self._token_file, authorization
                )
                self._authorization = authorization
            self._token, self._expires_at = token, time.monotonic() + max(0, expires - 60)
            return token


async def _login(client: _Client, code: str, verifier: str, redirect: str, path: Path) -> None:
    async with httpx.AsyncClient(timeout=10) as http:
        data = await _exchange(
            http,
            client,
            {
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": redirect,
            },
        )
    refresh = data.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        raise GoogleCalendarError(
            "calendar_authorization_required", "Google не выдал разрешение на фоновый доступ."
        )
    await asyncio.to_thread(
        save_calendar_authorization, path, CalendarAuthorization(client, refresh)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--credentials", type=Path, required=True, help="Desktop OAuth client JSON or folder"
    )
    parser.add_argument("--token-file", type=Path, help="Override the local authorization store")
    parser.add_argument(
        "--no-browser", action="store_true", help="Print the sign-in link without opening it"
    )
    args = parser.parse_args()
    try:
        client_path = _client_path(args.credentials.expanduser())
        client = _load_client(client_path)
        path = args.token_file.expanduser() if args.token_file else calendar_token_file()
        if client_path.resolve() == path.resolve():
            raise GoogleCalendarError(
                "calendar_credentials_unwritable", "Выберите отдельный файл для авторизации."
            )
        code, verifier, redirect = _receive_code(client, open_browser=not args.no_browser)
        asyncio.run(_login(client, code, verifier, redirect, path))
    except GoogleCalendarError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except OSError:
        print("Не удалось открыть настройки авторизации Google.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print("Авторизация Google сохранена локально.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
