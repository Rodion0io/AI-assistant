"""Execute agent commands in disposable, offline Linux containers."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from assistant.core import (
    OperationError,
    ShellPermission,
    ShellRequest,
    ShellResult,
    ShellType,
    ToolExecutionError,
    WorkspaceAccessError,
    WorkspaceBinding,
)

SANDBOX_IMAGE = "ai-assistant-sandbox:0.4"
MAX_COMMAND_CHARS = 8_000
_VOLUME_PREFIX = "ai-assistant-workspace-"
_VOLUME_LABEL = "org.ai-assistant.sandbox"
_VOLUME_LABEL_VALUE = "workspace-v1"
_SHELLS = {
    ShellType.BASH: ("/bin/bash", "--noprofile", "--norc", "-c"),
    ShellType.POWERSHELL: ("pwsh", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command"),
    ShellType.ZSH: ("/bin/zsh", "-f", "-c"),
}
_NO_PROXY_ENV = tuple(
    f"--env={name}="
    for setting in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY")
    for name in (setting, setting.lower())
)
_ISOLATION_FLAGS = (
    "--pull=never",
    "--init",
    "--read-only",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--cpus=1",
    "--memory=384m",
    "--memory-swap=384m",
    "--pids-limit=64",
    "--ulimit=nofile=256:256",
    "--ulimit=core=0:0",
    "--shm-size=8m",
    "--ipc=private",
    "--log-driver=none",
    *_NO_PROXY_ENV,
)
_CREATE_FLAGS = (
    "create",
    *_ISOLATION_FLAGS,
    "--network=none",
    "--user=65532:65532",
    "--workdir=/workspace",
    "--ulimit=fsize=33554432:33554432",
    "--tmpfs=/tmp:rw,nosuid,nodev,size=16m,mode=1777",
)
_LOG = logging.getLogger(__name__)


async def _capture(stream: asyncio.StreamReader, limit: int) -> tuple[str, bool]:
    raw = bytearray()
    truncated = False
    while chunk := await stream.read(8192):
        remaining = limit * 4 - len(raw)
        raw.extend(chunk[:remaining])
        truncated |= len(chunk) > remaining
    text = raw.decode("utf-8", errors="replace")
    return text[:limit], truncated or len(text) > limit


@dataclass(frozen=True)
class _DockerResult:
    code: int
    stdout: str
    stderr: str
    truncated: bool


async def _docker_command(
    docker: Path, *args: str, limit: int = 1024, env: Mapping[str, str] | None = None
) -> _DockerResult:
    launch = asyncio.create_task(
        asyncio.create_subprocess_exec(
            str(docker),
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
    )
    try:
        process = await asyncio.shield(launch)
        assert process.stdout is not None and process.stderr is not None
        async with asyncio.TaskGroup() as capture:
            stdout = capture.create_task(_capture(process.stdout, limit))
            stderr = capture.create_task(_capture(process.stderr, limit))
            wait = capture.create_task(process.wait())
        output, stdout_cut = stdout.result()
        error, stderr_cut = stderr.result()
        return _DockerResult(wait.result(), output, error, stdout_cut or stderr_cut)
    except asyncio.CancelledError:
        try:
            async with asyncio.timeout(2):
                process = await asyncio.shield(launch)
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                await process.communicate()
        except (OSError, TimeoutError):
            _LOG.warning("Docker client could not be reaped after cancellation.")
        raise


async def _remove_container(docker: Path, name: str) -> None:
    try:
        async with asyncio.timeout(3):
            result = await _docker_command(docker, "rm", "--force", name)
        if result.code and "No such container" not in result.stderr:
            _LOG.warning("Docker could not remove a sandbox container.")
    except (OSError, TimeoutError):
        _LOG.warning("Docker sandbox cleanup did not finish.")


async def inspect_sandbox_image(docker: Path) -> str:
    """Resolve the installed Linux sandbox image once in the trusted launcher."""
    try:
        async with asyncio.timeout(5):
            result = await _docker_command(
                docker,
                "image",
                "inspect",
                "--format={{.Os}} {{.Id}}",
                SANDBOX_IMAGE,
            )
    except (OSError, TimeoutError):
        raise ValueError("Docker недоступен. Проверьте запуск Docker Engine.") from None
    match = re.fullmatch(r"linux (sha256:[a-f0-9]{64})", result.stdout.strip())
    if result.code or match is None:
        raise ValueError(f"Соберите локальный образ {SANDBOX_IMAGE} из config/sandbox.")
    return match[1]


class DockerShellExecutor:
    def __init__(
        self, binding: WorkspaceBinding, docker: Path, image_id: str, workspace_id: str
    ) -> None:
        if not docker.is_absolute() or re.fullmatch(r"sha256:[a-f0-9]{64}", image_id) is None:
            raise ValueError("Sandbox needs a trusted Docker CLI and local image ID.")
        if re.fullmatch(r"[a-f0-9]{64}", workspace_id) is None:
            raise ValueError("Sandbox needs a canonical workspace ID.")
        self._binding = binding
        self._docker = docker
        self._image_id = image_id
        self._volume = _VOLUME_PREFIX + workspace_id

    @property
    def binding(self) -> WorkspaceBinding:
        return self._binding

    @property
    def available_shells(self) -> tuple[ShellType, ...]:
        """Shells provided and checked when building the documented sandbox image."""
        return tuple(_SHELLS)

    async def execute(self, request: ShellRequest, *, permission: ShellPermission) -> ShellResult:
        if request.binding != self.binding or permission.binding != self.binding:
            raise WorkspaceAccessError(
                OperationError("workspace_scope_mismatch", "Sandbox belongs to another run.")
            )
        if (
            request.shell not in permission.shells
            or request.working_directory not in permission.working_directories
            or request.working_directory != "."
            or permission.write_permission is not None
            or request.timeout_s > 30
            or request.max_output_chars > 32_000
            or len(request.command) > MAX_COMMAND_CHARS
        ):
            raise ToolExecutionError(
                OperationError("shell_not_allowed", "Sandbox execution is not authorized.")
            )

        name = f"ai-assistant-sandbox-{uuid4().hex}"
        limit = request.max_output_chars
        try:
            async with asyncio.timeout(request.timeout_s):
                await self._prepare_volume()
                created = await _docker_command(
                    self._docker,
                    *_CREATE_FLAGS,
                    "--mount",
                    f"type=volume,source={self._volume},target=/workspace",
                    "--name",
                    name,
                    self._image_id,
                    "/usr/bin/timeout",
                    "--signal=KILL",
                    f"{request.timeout_s + 0.5:.3f}s",
                    *_SHELLS[request.shell],
                    request.command,
                )
                if created.code:
                    raise ToolExecutionError(
                        OperationError("shell_unavailable", "Docker could not create the sandbox.")
                    )
                output = await _docker_command(
                    self._docker,
                    "start",
                    "--attach",
                    name,
                    limit=limit,
                )
                state = await _docker_command(
                    self._docker,
                    "inspect",
                    "--format={{.State.Status}} {{.State.ExitCode}}",
                    name,
                )
        except TimeoutError:
            return ShellResult(request.tool_call_id, timed_out=True, outcome_unknown=True)
        except OSError:
            return ShellResult(request.tool_call_id, outcome_unknown=True)
        finally:
            cleanup = asyncio.create_task(_remove_container(self._docker, name))
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await asyncio.shield(cleanup)
                raise

        match = re.fullmatch(r"exited ([0-9]+)", state.stdout.strip())
        if state.code or match is None:
            return ShellResult(request.tool_call_id, outcome_unknown=True)
        remaining = limit - len(output.stdout)
        return ShellResult(
            request.tool_call_id,
            stdout=output.stdout,
            stderr=output.stderr[:remaining],
            exit_code=int(match[1]),
            output_truncated=output.truncated or len(output.stderr) > remaining,
        )

    async def _prepare_volume(self) -> None:
        created = await _docker_command(
            self._docker,
            "volume",
            "create",
            "--driver=local",
            f"--label={_VOLUME_LABEL}={_VOLUME_LABEL_VALUE}",
            self._volume,
        )
        if not created.code:
            details = await _docker_command(
                self._docker,
                "volume",
                "inspect",
                f"--format={{{{.Driver}}}} {{{{.Scope}}}} {{{{len .Options}}}} "
                f'{{{{index .Labels "{_VOLUME_LABEL}"}}}}',
                self._volume,
            )
            if (
                not details.code
                and details.stdout.strip() == f"local local 0 {_VOLUME_LABEL_VALUE}"
            ):
                return
        raise ToolExecutionError(
            OperationError("shell_unavailable", "Docker sandbox workspace is unavailable.")
        )
