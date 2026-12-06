"""Run structured Git operations in Docker for an explicitly selected worktree."""

from __future__ import annotations

import asyncio
import os
import re
import stat
from base64 import b64encode
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from assistant.capabilities.tools import (
    Arguments,
    CapabilityError,
    CapabilityTool,
    Handler,
    argument_text,
    text_property,
)
from assistant.core import JsonValue, Tool, ToolContext, WorkspaceBinding

from .sandbox import _ISOLATION_FLAGS, _docker_command, _DockerResult, _remove_container

_LOCAL = (
    "git",
    "--no-pager",
    "--literal-pathspecs",
    "-c",
    "safe.directory=/repo",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "maintenance.auto=false",
    "--git-dir=/repo/.git",
    "--work-tree=/repo",
)
_READ = {
    "status": ("status", "--short", "--branch"),
    "diff": ("diff", "--no-ext-diff", "--no-textconv"),
    "diff_staged": ("diff", "--cached", "--no-ext-diff", "--no-textconv"),
    "log": ("log", "-n", "15", "--oneline"),
    "branches": ("branch", "--all", "--list"),
}
_REMOTE_OPERATIONS = ("fetch", "pull", "push")
_ORIGIN = re.compile(
    r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
    r"([A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+?)(?:\.git)?/?",
    re.IGNORECASE,
)
_REPOSITORY_MENTION = re.compile(
    r"(?<![\w./:@-])(?:https://github\.com/)?"
    r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+/?(?![\w./-])",
    re.IGNORECASE,
)


def _repository(value: str) -> str | None:
    value = value.strip()
    match = _ORIGIN.fullmatch(
        value if "://" in value or "@" in value else f"https://github.com/{value}"
    )
    if match is None or match[1].split("/")[1] in (".", ".."):
        return None
    return match[1]


def github_repository_hint(text: str, *, allow_slug: bool = False) -> str | None:
    """Extract one unambiguous repository reference from the owner's turn."""
    matches = {
        repo.casefold(): repo
        for match in _REPOSITORY_MENTION.finditer(text)
        if allow_slug or match.group().casefold().startswith("https://github.com/")
        if (repo := _repository(match.group().rstrip("."))) is not None
    }
    if not matches and not allow_slug:
        return _repository(text.strip().strip("`<>"))
    return next(iter(matches.values())) if len(matches) == 1 else None


def _ordinary_directory(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _git_output(output: _DockerResult) -> dict[str, JsonValue]:
    if output.code:
        detail = output.stderr.strip() or output.stdout.strip() or "Git returned an error."
        raise CapabilityError("git_operation_failed", detail[:1400])
    return {
        "output": output.stdout.strip(),
        "detail": output.stderr.strip(),
        "truncated": output.truncated,
    }


def _operation(name: str, args: Arguments) -> str:
    return name.removeprefix("git_") if name != "git" else argument_text(args, "operation")


def _git_tool(
    name: str, execute: Handler, binding: WorkspaceBinding, *, origin: str | None = None
) -> Tool:
    if name == "git_commit":
        return CapabilityTool(
            name,
            "Make one local Git commit from already staged changes. Return Git output.",
            {"message": text_property(2500)},
            ["message"],
            execute,
            binding=binding,
        )
    repository_field = {
        **text_property(250),
        "description": "GitHub URL or owner/name. Defaults to the current clone.",
    }
    if name == "git_push":
        default = f" Current origin: {origin}." if origin else ""
        return CapabilityTool(
            name,
            "Publish the current local branch. Use the existing origin or the user's GitHub URL."
            + default,
            {"repository": repository_field},
            [],
            execute,
            binding=binding,
        )
    return CapabilityTool(
        name,
        "Read Git status, diff or log, manage the index and branches, fetch or pull. "
        "stage and unstage need paths. create_branch and switch_branch need a branch name.",
        {
            "operation": {
                "enum": [
                    *_READ,
                    "stage",
                    "unstage",
                    "create_branch",
                    "switch_branch",
                    "fetch",
                    "pull",
                ]
            },
            "paths": {"type": "array", "items": text_property(350), "minItems": 1, "maxItems": 40},
            "branch": text_property(120),
        },
        ["operation"],
        execute,
        binding=binding,
    )


def _paths(arguments: Arguments) -> tuple[str, ...]:
    raw = arguments.get("paths")
    if not isinstance(raw, list) or not raw or len(raw) > 40:
        raise CapabilityError("invalid_arguments", "Provide a list of workspace-relative paths.")
    paths: list[str] = []
    for path in raw:
        if (
            not isinstance(path, str)
            or not path
            or any(ord(char) < 32 or char in "\\:" for char in path)
            or any(part.lower() in ("", ".", "..", ".git") for part in path.split("/"))
        ):
            raise CapabilityError("invalid_arguments", "Use explicit relative Git paths.")
        paths.append(path)
    return tuple(paths)


@dataclass(frozen=True)
class DockerGit:
    docker: Path
    image: str
    root: Path
    token: str | None = field(default=None, repr=False)
    publish: bool = False
    author: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        if (
            not self.root.is_absolute()
            or any(char in str(self.root) for char in ',\r\n"')
            or not self.docker.is_absolute()
            or re.fullmatch(r"sha256:[a-f0-9]{64}", self.image) is None
        ):
            raise ValueError("Укажи обычный корень репозитория и доверенный Docker Runtime.")
        self._check_git_directory()

    def _check_git_directory(self) -> None:
        if not _ordinary_directory(self.root / ".git"):
            raise ValueError("Режиму --git нужна обычная папка .git в корне workspace.")

    async def origin(self) -> str | None:
        result = await self._execute(
            (*_LOCAL, "config", "--local", "--no-includes", "--get", "remote.origin.url")
        )
        return _repository(result.stdout.strip()) if not result.code else None

    def tool(
        self,
        binding: WorkspaceBinding,
        origin: str | None,
        name: str = "git",
        *,
        approved_target: str | None = None,
    ) -> Tool:
        async def execute(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
            return await self._perform(name, args, origin, approved_target=approved_target)

        return _git_tool(name, execute, binding, origin=origin)

    async def _perform(
        self,
        name: str,
        args: Arguments,
        origin: str | None,
        *,
        approved_target: str | None = None,
    ) -> dict[str, JsonValue]:
        operation = _operation(name, args)
        if operation in _READ:
            return _git_output(await self._execute((*_LOCAL, *_READ[operation])))
        if operation not in _REMOTE_OPERATIONS:
            return _git_output(
                await self._execute((*_LOCAL, *self._local_write(operation, args)), writable=True)
            )

        target = origin
        if operation == "push":
            if not self.publish:
                raise CapabilityError("git_publish_disabled", "Start the CLI with --git-publish.")
            if "repository" in args:
                named_target = _repository(argument_text(args, "repository"))
                authorized = approved_target or origin
                if (
                    named_target is None
                    or authorized is None
                    or named_target.casefold() != authorized.casefold()
                ):
                    raise CapabilityError(
                        "git_repository_required",
                        "The push destination must match the user's URL or origin.",
                    )
                target = named_target
            elif approved_target is not None and (
                origin is None or approved_target.casefold() != origin.casefold()
            ):
                raise CapabilityError(
                    "git_repository_required",
                    "The requested push destination needs a repository argument.",
                )
            if target is None:
                raise CapabilityError("git_repository_required", "Git has no push destination.")
            if not self.token:
                raise CapabilityError(
                    "git_remote_not_configured", "Set ASSISTANT_GITHUB_TOKEN for push."
                )
        if target is None:
            raise CapabilityError("git_remote_not_configured", "Use a GitHub origin.")

        return _git_output(
            await self._execute(
                (
                    "python3",
                    "/usr/local/lib/assistant/git_transfer.py",
                    operation,
                    f"https://github.com/{target}.git",
                ),
                writable=operation != "push",
                network=True,
            )
        )

    def _local_write(self, operation: str, args: Arguments) -> tuple[str, ...]:
        if operation == "stage":
            return ("add", "--", *_paths(args))
        if operation == "unstage":
            return ("reset", "--", *_paths(args))
        if operation == "commit":
            return ("commit", "--no-gpg-sign", "-m", argument_text(args, "message"))
        if operation in ("create_branch", "switch_branch"):
            branch = argument_text(args, "branch")
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,119}", branch) is None:
                raise CapabilityError("invalid_arguments", "Use a valid local branch name.")
            if operation == "create_branch":
                return ("branch", "--", branch)
            return ("switch", "--no-recurse-submodules", "--", branch)
        raise CapabilityError("invalid_arguments", "Unknown Git operation.")

    async def _execute(
        self, command: tuple[str, ...], *, writable: bool = False, network: bool = False
    ) -> _DockerResult:
        try:
            await asyncio.to_thread(self._check_git_directory)
        except ValueError as exc:
            raise CapabilityError("git_workspace_unavailable", str(exc)) from None
        return await _run_git_container(
            self.docker,
            self.image,
            self.root,
            command,
            writable=writable,
            network=network,
            token=self.token,
            author=self.author,
        )


@dataclass
class GitClones:
    """Keep local clones under the owner's workspace and select them by GitHub name."""

    docker: Path
    image: str
    workspace: Path
    token: str = field(repr=False)
    publish: bool = False
    author: tuple[str, str] | None = None
    active: str | None = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    def _collection(self) -> Path:
        collection = self.workspace / "github"
        collection.mkdir(exist_ok=True)
        if not _ordinary_directory(collection) or collection.resolve(strict=True) != collection:
            raise CapabilityError("git_workspace_unavailable", "Каталог для клонов недоступен.")
        return collection

    @staticmethod
    def _destination(collection: Path, repository: str) -> Path:
        normalized = repository.lower()
        name = normalized.split("/", 1)[1][:42].rstrip(".")
        suffix = sha256(normalized.encode("ascii")).hexdigest()[:12]
        return collection / f"repo-{name}-{suffix}"

    def _local_checkout(self, repository: str) -> DockerGit:
        collection = self._collection()
        directory = self._destination(collection, repository)
        if not _ordinary_directory(directory) or directory.resolve(strict=True) != directory:
            raise CapabilityError(
                "git_checkout_required",
                f"There is no local clone of {repository}.",
            )
        try:
            return DockerGit(
                self.docker, self.image, directory, self.token, self.publish, self.author
            )
        except ValueError as exc:
            raise CapabilityError("git_workspace_unavailable", str(exc)) from None

    async def _checkout(self, repository: str) -> DockerGit:
        runner = await asyncio.to_thread(self._local_checkout, repository)
        origin = await runner.origin()
        if origin is None or origin.casefold() != repository.casefold():
            raise CapabilityError("git_origin_changed", "Адрес origin клона изменился.")
        return runner

    @staticmethod
    def _publish_clone(candidate: Path, destination: Path) -> None:
        if not _ordinary_directory(candidate / ".git"):
            raise CapabilityError("git_clone_failed", "Git не создал рабочую копию.")
        if os.path.lexists(destination):
            raise CapabilityError("git_clone_conflict", "Папка репозитория уже занята.")
        candidate.rename(destination)

    def clone_tool(self, binding: WorkspaceBinding, approved_repository: str | None) -> Tool:
        async def execute(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
            if approved_repository is None:
                raise CapabilityError(
                    "git_repository_required",
                    "The user has not supplied a GitHub repository URL.",
                )
            target = _repository(argument_text(args, "repository"))
            if target is None or target.casefold() != approved_repository.casefold():
                raise CapabilityError(
                    "git_repository_required",
                    "The clone URL must match the user's GitHub repository.",
                )

            async with self._lock:
                collection = await asyncio.to_thread(self._collection)
                destination = self._destination(collection, approved_repository)
                existing = await asyncio.to_thread(os.path.lexists, destination)
                if existing:
                    await self._checkout(approved_repository)
                else:
                    temporary = await asyncio.to_thread(
                        TemporaryDirectory, prefix="clone-", dir=collection
                    )
                    try:
                        candidate = await asyncio.to_thread(
                            Path(temporary.name).resolve, strict=True
                        )
                        if candidate.parent != collection or destination.parent != collection:
                            raise CapabilityError(
                                "git_workspace_unavailable", "Папка клона недоступна."
                            )
                        _git_output(
                            await _run_git_container(
                                self.docker,
                                self.image,
                                candidate,
                                (
                                    "python3",
                                    "/usr/local/lib/assistant/git_transfer.py",
                                    "clone",
                                    f"https://github.com/{approved_repository}.git",
                                ),
                                writable=True,
                                network=True,
                                token=self.token,
                            )
                        )
                        await asyncio.to_thread(self._publish_clone, candidate, destination)
                    finally:
                        await asyncio.to_thread(temporary.cleanup)
                self.active = approved_repository
            return {
                "repository": approved_repository,
                "path": str(destination.relative_to(self.workspace)),
                "already_cloned": existing,
            }

        return CapabilityTool(
            "git_clone",
            "Clone a GitHub repository into the local workspace. Use the user's URL.",
            {"repository": text_property(250)},
            ["repository"],
            execute,
            binding=binding,
        )

    def tool(self, binding: WorkspaceBinding, name: str, approved_repository: str | None) -> Tool:
        async def execute(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
            repository = approved_repository or self.active
            if repository is None:
                raise CapabilityError(
                    "git_repository_required",
                    "No local GitHub clone is selected.",
                )
            async with self._lock:
                runner = await self._checkout(repository)
                result = await runner._perform(
                    name, args, repository, approved_target=approved_repository
                )
                self.active = repository
                return result

        return _git_tool(name, execute, binding, origin=self.active)


async def _run_git_container(
    docker: Path,
    image: str,
    root: Path,
    command: tuple[str, ...],
    *,
    writable: bool = False,
    network: bool = False,
    token: str | None = None,
    author: tuple[str, str] | None = None,
) -> _DockerResult:
    if not root.is_absolute() or any(char in str(root) for char in ',\r\n"'):
        raise CapabilityError("git_workspace_unavailable", "Некорректный путь для монтирования.")
    name = f"ai-assistant-git-{uuid4().hex}"
    uid = getattr(os, "getuid", lambda: 65532)()
    gid = getattr(os, "getgid", lambda: 65532)()
    user = f"{uid}:{gid}"
    mount = f"type=bind,source={root},target=/repo"
    env = os.environ.copy()
    forwarded: list[str] = []
    auth = ""
    if network and token:
        auth = b64encode(f"x-access-token:{token}".encode()).decode("ascii")
        env["ASSISTANT_GIT_HTTP_AUTH"] = auth
        forwarded.append("--env=ASSISTANT_GIT_HTTP_AUTH")
    if author is not None and writable and not network:
        name_value, email = author
        for variable, value in (
            ("GIT_AUTHOR_NAME", name_value),
            ("GIT_AUTHOR_EMAIL", email),
            ("GIT_COMMITTER_NAME", name_value),
            ("GIT_COMMITTER_EMAIL", email),
        ):
            env[variable] = value
            forwarded.append(f"--env={variable}")
    try:
        async with asyncio.timeout(25):
            created = await _docker_command(
                docker,
                "create",
                *_ISOLATION_FLAGS,
                "--name",
                name,
                "--network=bridge" if network else "--network=none",
                f"--user={user}",
                "--workdir=/repo",
                "--tmpfs=/tmp:rw,nosuid,nodev,size=128m",
                "--env=GIT_CONFIG_NOSYSTEM=1",
                "--env=GIT_CONFIG_GLOBAL=/dev/null",
                "--env=GIT_TERMINAL_PROMPT=0",
                "--env=GIT_OPTIONAL_LOCKS=0",
                *forwarded,
                "--mount",
                mount if writable else f"{mount},readonly",
                image,
                "/usr/bin/timeout",
                "--signal=KILL",
                "24s",
                *command,
                env=env,
            )
            if created.code:
                raise CapabilityError("git_unavailable", "Docker could not mount the Git worktree.")
            output = await _docker_command(docker, "start", "--attach", name, limit=4500)
            state = await _docker_command(
                docker, "inspect", "--format={{.State.Status}} {{.State.ExitCode}}", name
            )
    except (OSError, TimeoutError):
        raise CapabilityError("git_outcome_unknown", "Check Git status before retrying.") from None
    finally:
        cleanup = asyncio.create_task(_remove_container(docker, name))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await asyncio.shield(cleanup)
            raise

    match = re.fullmatch(r"exited ([0-9]+)", state.stdout.strip())
    if match is None or state.code or int(match[1]) in (124, 137):
        raise CapabilityError("git_outcome_unknown", "Check Git status before retrying.")
    stdout, stderr = output.stdout, output.stderr
    for secret in (token, auth):
        if secret:
            stdout, stderr = (
                stdout.replace(secret, "[redacted]"),
                stderr.replace(secret, "[redacted]"),
            )
    return _DockerResult(int(match[1]), stdout, stderr, output.truncated)
