"""Prepare installed local infrastructure from the assistant's launcher."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

from .gateway import GatewayConfig
from .sandbox import SANDBOX_IMAGE, _docker_command, inspect_sandbox_image

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_GATEWAY_HOSTS = {"localhost", "127.0.0.1"}
_OLLAMA_DESKTOP_URL = "http://host.docker.internal:11434"
_OLLAMA_LOOPBACK = "http://127.0.0.1:11434/api/version"
_OLLAMA_PROCESS: subprocess.Popen[bytes] | None = None


def _find_executable(name: str) -> Path:
    filename = f"{name}.exe" if sys.platform == "win32" else name
    for entry in os.get_exec_path():
        candidate = Path(entry) / filename
        if candidate.is_absolute() and shutil.which(str(candidate)):
            return candidate.resolve()
    raise ValueError(f"Для локального запуска установите {name} и добавьте его в PATH.")


async def _wait_until(probe: Callable[[], Awaitable[bool]], seconds: float) -> bool:
    try:
        async with asyncio.timeout(seconds):
            while not await probe():  # noqa: ASYNC110 - poll a process owned by the platform
                await asyncio.sleep(0.5)
        return True
    except TimeoutError:
        return False


async def _engine_os(docker: Path) -> str:
    try:
        async with asyncio.timeout(4):
            result = await _docker_command(docker, "info", "--format={{.OSType}}")
    except (OSError, TimeoutError):
        return ""
    return result.stdout.strip() if result.code == 0 else ""


async def _prepare_docker() -> Path:
    docker = await asyncio.to_thread(_find_executable, "docker")
    os_type = await _engine_os(docker)
    if not os_type and sys.platform in {"win32", "darwin"}:
        try:
            async with asyncio.timeout(15):
                launch = await _docker_command(docker, "desktop", "start", "--detach")
        except (OSError, TimeoutError):
            raise ValueError("Docker Desktop не удалось запустить.") from None
        if launch.code:
            raise ValueError("Docker Desktop отклонил автоматический запуск.")

        async def engine_started() -> bool:
            nonlocal os_type
            os_type = await _engine_os(docker)
            return bool(os_type)

        await _wait_until(engine_started, 90)
    if not os_type:
        raise ValueError("Docker Engine недоступен. Проверьте установку и права доступа к Docker.")
    if os_type != "linux":
        raise ValueError("Для песочницы требуется Docker в режиме Linux-контейнеров.")
    return docker


async def prepare_sandbox() -> tuple[Path, str]:
    """Start Docker Desktop when needed and resolve or build the checked-in image."""
    docker = await _prepare_docker()
    try:
        return docker, await inspect_sandbox_image(docker)
    except ValueError:
        pass
    try:
        async with asyncio.timeout(600):
            build = await _docker_command(
                docker,
                "build",
                "--tag",
                SANDBOX_IMAGE,
                str(_PROJECT_ROOT / "config" / "sandbox"),
            )
    except (OSError, TimeoutError):
        raise ValueError("Не удалось завершить автоматическую сборку песочницы.") from None
    if build.code:
        raise ValueError("Docker не собрал образ песочницы. Проверьте сеть и место на диске.")
    return docker, await inspect_sandbox_image(docker)


async def _http_status(client: httpx.AsyncClient, url: str) -> int | None:
    try:
        async with client.stream("GET", url) as response:
            return response.status_code
    except httpx.RequestError:
        return None


def _start_ollama(executable: Path) -> None:
    global _OLLAMA_PROCESS
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(
            ("ASSISTANT_", "LITELLM_", "MEMORY_", "GOOGLE_", "BRAVE_", "OPENAI_")
        )
    }
    _OLLAMA_PROCESS = subprocess.Popen(
        [str(executable), "serve"],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        start_new_session=sys.platform != "win32",
    )


async def _prepare_ollama(client: httpx.AsyncClient) -> None:
    base = (os.environ.get("OLLAMA_API_BASE") or _OLLAMA_DESKTOP_URL).rstrip("/")
    if base != _OLLAMA_DESKTOP_URL:
        return

    async def healthy() -> bool:
        return await _http_status(client, _OLLAMA_LOOPBACK) == 200

    if await healthy():
        return
    executable = await asyncio.to_thread(_find_executable, "ollama")
    try:
        await asyncio.to_thread(_start_ollama, executable)
    except OSError:
        raise ValueError("Ollama не удалось запустить.") from None
    if not await _wait_until(healthy, 30):
        raise ValueError("Ollama не ответила на порту 11434 после автоматического запуска.")


async def prepare_gateway(config: GatewayConfig, *, docker: Path | None = None) -> None:
    """Bring up the repository's local LiteLLM deployment if its port is offline."""
    endpoint = httpx.URL(config.endpoint)
    if (
        endpoint.scheme != "http"
        or endpoint.host not in _LOCAL_GATEWAY_HOSTS
        or endpoint.port != 4000
    ):
        return

    health_url = str(endpoint.copy_with(path="/health/liveliness"))
    async with httpx.AsyncClient(timeout=2, trust_env=False, follow_redirects=False) as client:

        async def healthy() -> bool:
            status = await _http_status(client, health_url)
            return status in {200, 401, 403}

        status = await _http_status(client, health_url)
        if status in {200, 401, 403}:
            return
        if status is not None:
            if await _wait_until(healthy, 60):
                return
            raise ValueError("На порту 4000 есть сервис, но LiteLLM не прошёл проверку готовности.")

        required = ("LITELLM_DB_PASSWORD", "LITELLM_MASTER_KEY", "MEMORY_DB_PASSWORD")
        missing = [key for key in required if not os.environ.get(key, "").strip()]
        if missing:
            raise ValueError("Для локального шлюза задайте " + ", ".join(missing) + " в .env.")
        docker = docker if docker is not None else await _prepare_docker()
        await _prepare_ollama(client)
        try:
            async with asyncio.timeout(360):
                started = await _docker_command(
                    docker,
                    "compose",
                    "--project-directory",
                    str(_PROJECT_ROOT),
                    "-f",
                    str(_PROJECT_ROOT / "compose.gateway.yaml"),
                    "up",
                    "-d",
                    "litellm",
                )
        except (OSError, TimeoutError):
            raise ValueError("Не удалось завершить запуск локального LiteLLM.") from None
        if started.code and not await healthy():
            raise ValueError("Docker Compose не смог запустить локальный LiteLLM.")
        if not await _wait_until(healthy, 90):
            raise ValueError("Локальный LiteLLM не ответил на порту 4000 после запуска.")
