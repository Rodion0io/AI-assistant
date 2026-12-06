"""Run structured Git operations in Docker for an explicitly selected worktree."""

from __future__ import annotations

import asyncio
import os
import re
import stat
from base64 import b64encode
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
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
_WORKTREE_NAME = re.compile(r"worktree-[a-z0-9-]{1,42}-[a-f0-9]{12}")
_ADMIN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_REMOTE_OPERATIONS = ("fetch", "pull", "push")
_ORIGIN = re.compile(
    r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
    r"([A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+?)(?:\.git)?/?",
    re.IGNORECASE,
)
_ESCAPED_GITHUB_URL = re.compile(r"https\\://github\.com/", re.IGNORECASE)
_REPOSITORY_MENTION = re.compile(
    r"(?<![\w./:@-])(?:https://github\.com/)?"
    r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+/?(?![\w./-])",
    re.IGNORECASE,
)


def _repository(value: str) -> str | None:
    value = _ESCAPED_GITHUB_URL.sub("https://github.com/", value.strip())
    match = _ORIGIN.fullmatch(
        value if "://" in value or "@" in value else f"https://github.com/{value}"
    )
    if match is None or match[1].split("/")[1] in (".", ".."):
        return None
    return match[1]


def github_repository_hint(text: str, *, allow_slug: bool = False) -> str | None:
    """Extract one unambiguous repository reference from the owner's turn."""
    text = _ESCAPED_GITHUB_URL.sub("https://github.com/", text)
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


def _ordinary_absolute_directory(path: Path) -> bool:
    return _ordinary_directory(path) and path.resolve(strict=True) == path


def _metadata(path: Path) -> str:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or info.st_size > 8192
    ):
        raise ValueError("Invalid linked worktree metadata.")
    with path.open(encoding="utf-8") as stream:
        return stream.read(8193).rstrip("\r\n")


def _replace_metadata(path: Path, content: str) -> None:
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _worktree_admin(common: Path, name: str) -> Path:
    parent = common / "worktrees"
    if (
        _ADMIN_NAME.fullmatch(name) is None
        or not _ordinary_absolute_directory(common)
        or not _ordinary_absolute_directory(parent)
    ):
        raise ValueError("Invalid linked worktree directory.")
    admin = parent / name
    if not _ordinary_absolute_directory(admin) or _metadata(admin / "commondir") != "../..":
        raise ValueError("Invalid linked worktree directory.")
    return admin


def _metadata_target(path: Path, prefix: str = "") -> Path:
    metadata = _metadata(path)
    value = metadata.removeprefix(prefix)
    if not metadata.startswith(prefix) or not value or any(ord(char) < 32 for char in value):
        raise ValueError("Invalid linked worktree path.")
    return Path(os.path.abspath(path.parent / value))


def _linked_gitdir(root: Path, admin: Path) -> bool:
    common = admin.parent.parent
    return (
        _ordinary_absolute_directory(root)
        and common.name == ".git"
        and _worktree_admin(common, admin.name) == admin
        and _metadata_target(root / ".git", "gitdir: ") == admin
        and _metadata_target(admin / "gitdir") == root / ".git"
    )


def _branch(value: str) -> str:
    if (
        not value
        or len(value) > 120
        or value.startswith("-")
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise CapabilityError("invalid_arguments", "Use a branch name or commit SHA.")
    return value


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
    if name == "git_create_branch":
        return CapabilityTool(
            name,
            "Create one local branch from the current commit in the selected Git repository.",
            {"branch": text_property(120)},
            ["branch"],
            execute,
            binding=binding,
        )
    if name == "git_worktree":
        return CapabilityTool(
            name,
            "Create, list, or select separate Git working trees. Create changes the active "
            "Git checkout for subsequent calls. It needs a new branch and takes an optional "
            "base revision (HEAD by default). List shows checkout names, branches, and paths. "
            "Select uses a checkout name shown by list, or primary.",
            {
                "operation": {"enum": ["create", "list", "select"]},
                "branch": text_property(120),
                "base": text_property(120),
                "name": text_property(80),
            },
            ["operation"],
            execute,
            binding=binding,
        )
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
            "Publish the named local branch, or the checked-out branch if branch is omitted. "
            "Use the existing origin or the user's GitHub URL." + default,
            {"repository": repository_field, "branch": text_property(120)},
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
    admin: Path | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (
            not self.root.is_absolute()
            or any(char in str(self.root) for char in ',\r\n"')
            or not self.docker.is_absolute()
            or re.fullmatch(r"sha256:[a-f0-9]{64}", self.image) is None
        ):
            raise ValueError("Укажи обычный корень репозитория и доверенный Docker Runtime.")
        if self.admin is None and not _ordinary_directory(self.root / ".git"):
            try:
                admin = _metadata_target(self.root / ".git", "gitdir: ")
            except (OSError, ValueError):
                raise ValueError("В выбранной папке нет рабочей копии Git.") from None
            object.__setattr__(self, "admin", admin)
        self._check_git_directory()

    @property
    def common_dir(self) -> Path:
        return self.root / ".git" if self.admin is None else self.admin.parent.parent

    def _check_git_directory(self) -> None:
        if self.admin is not None:
            try:
                if _linked_gitdir(self.root, self.admin):
                    return
            except (OSError, ValueError):
                pass
            raise ValueError("Связанная рабочая копия Git недоступна.")
        if not _ordinary_directory(self.root / ".git"):
            raise ValueError("Режиму --git нужна обычная папка .git в корне workspace.")

    @property
    def _local(self) -> tuple[str, ...]:
        if self.admin is None:
            return _LOCAL
        return (*_LOCAL[:-2], f"--git-dir=/common/worktrees/{self.admin.name}", _LOCAL[-1])

    async def check(self) -> None:
        result = await self._execute((*self._local, "rev-parse", "--is-inside-work-tree"))
        if result.code or result.stdout.strip() != "true":
            raise CapabilityError("git_workspace_unavailable", "Рабочая копия Git недоступна.")

    async def origin(self) -> str | None:
        result = await self._execute(
            (*self._local, "config", "--local", "--no-includes", "--get", "remote.origin.url")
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
            return _git_output(await self._execute((*self._local, *_READ[operation])))
        if operation not in _REMOTE_OPERATIONS:
            result = _git_output(
                await self._execute(
                    (*self._local, *self._local_write(operation, args)), writable=True
                )
            )
            if operation == "create_branch":
                result["branch"] = argument_text(args, "branch")
            return result

        target = origin
        branch = None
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
            if "branch" in args:
                branch = _branch(argument_text(args, "branch"))
        if target is None:
            raise CapabilityError("git_remote_not_configured", "Use a GitHub origin.")

        result = _git_output(
            await self._execute(
                (
                    "python3",
                    "/usr/local/lib/assistant/git_transfer.py",
                    operation,
                    f"https://github.com/{target}.git",
                    *(() if self.admin is None else (f"/common/worktrees/{self.admin.name}",)),
                    *(() if branch is None else (f"--branch={branch}",)),
                ),
                writable=operation != "push",
                network=True,
            )
        )
        if operation == "push":
            result.update(repository=target, branch=branch)
        return result

    def _local_write(self, operation: str, args: Arguments) -> tuple[str, ...]:
        if operation == "stage":
            return ("add", "--", *_paths(args))
        if operation == "unstage":
            return ("reset", "--", *_paths(args))
        if operation == "commit":
            return ("commit", "--no-gpg-sign", "-m", argument_text(args, "message"))
        if operation in ("create_branch", "switch_branch"):
            branch = _branch(argument_text(args, "branch"))
            if operation == "create_branch":
                return ("branch", "--", branch)
            return ("switch", "--no-recurse-submodules", "--", branch)
        raise CapabilityError("invalid_arguments", "Unknown Git operation.")

    async def _execute(
        self,
        command: tuple[str, ...],
        *,
        writable: bool = False,
        network: bool = False,
        mounts: tuple[tuple[Path, str], ...] = (),
    ) -> _DockerResult:
        try:
            await asyncio.to_thread(self._check_git_directory)
        except ValueError as exc:
            raise CapabilityError("git_workspace_unavailable", str(exc)) from None
        if self.admin is not None:
            mounts += ((self.common_dir, "/common"),)
        return await _run_git_container(
            self.docker,
            self.image,
            self.root,
            command,
            writable=writable,
            network=network,
            token=self.token,
            author=self.author,
            mounts=mounts,
        )


@dataclass
class GitWorktrees:
    primary: DockerGit
    active: str = field(default="primary", init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    def _collection(self, *, create: bool = False) -> Path:
        if not _ordinary_absolute_directory(self.primary.root):
            raise ValueError("Invalid primary checkout directory.")
        repository = self.primary.common_dir.parent.resolve(strict=True)
        parent = repository.parent / ".assistant-worktrees"
        repository_id = sha256(os.fsencode(repository)).hexdigest()[:16]
        for directory in (parent, parent / repository_id):
            if create:
                directory.mkdir(exist_ok=True)
            if os.path.lexists(directory) and not _ordinary_absolute_directory(directory):
                raise ValueError("Invalid worktree storage directory.")
        return parent / repository_id

    def _runner(self, name: str) -> DockerGit:
        if name == "primary":
            return self.primary
        if _WORKTREE_NAME.fullmatch(name) is None:
            raise ValueError("Invalid worktree name.")
        path = self._collection() / name
        if not _ordinary_absolute_directory(path):
            raise ValueError("Worktree does not exist.")
        runner = replace(self.primary, root=path, admin=None)
        if runner.admin is None or runner.common_dir != self.primary.common_dir:
            raise ValueError("Worktree does not belong to this repository.")
        return runner

    @property
    def active_root(self) -> Path:
        return self._runner(self.active).root

    @staticmethod
    def _detail(name: str, runner: DockerGit) -> dict[str, JsonValue]:
        branch: str | None = None
        try:
            runner._check_git_directory()
            head = _metadata((runner.admin or runner.root / ".git") / "HEAD")
            prefix = "ref: refs/heads/"
            if head.startswith(prefix) and len(head) <= 256 and "\n" not in head:
                branch = head[len(prefix) :]
        except (OSError, ValueError):
            pass
        return {"name": name, "branch": branch, "path": str(runner.root)}

    def _list(self) -> dict[str, JsonValue]:
        collection = self._collection()
        names: list[JsonValue] = ["primary"]
        details: list[JsonValue] = [self._detail("primary", self.primary)]
        if collection.is_dir():
            for entry in sorted(collection.iterdir()):
                try:
                    runner = self._runner(entry.name)
                except (OSError, ValueError):
                    continue
                if runner.root == self.primary.root:
                    continue
                names.append(entry.name)
                details.append(self._detail(entry.name, runner))
        return {"active": self.active, "worktrees": names, "details": details}

    async def overview(self) -> str:
        async with self._lock:
            data = await asyncio.to_thread(self._list)
        details = data["details"]
        assert isinstance(details, list)
        lines: list[str] = []
        for item in details:
            assert isinstance(item, dict)
            name, branch, path = item["name"], item["branch"], item["path"]
            label = branch if branch is not None else "detached HEAD"
            if name == data["active"]:
                lines.insert(0, f"Текущая ветка: {label}")
            lines.append(f"- {name} [{label}] {path}")
        return "\n".join(lines)

    def _reserve(self, name: str) -> Path:
        root = self._collection(create=True) / name
        if os.path.lexists(root):
            raise CapabilityError("git_worktree_exists", f"Worktree already exists: {name}.")
        root.mkdir()
        return root

    def _finish(self, root: Path, mount: str) -> None:
        marker = root / ".git"
        container_gitdir = "/repo/.git" if self.primary.admin is None else "/common"
        admin_prefix = f"gitdir: {container_gitdir}/worktrees/"
        if not _ordinary_absolute_directory(root):
            raise ValueError("Worktree directory changed.")
        pointer = _metadata(marker)
        if not pointer.startswith(admin_prefix):
            raise ValueError("Invalid worktree metadata.")
        admin = _worktree_admin(self.primary.common_dir, pointer[len(admin_prefix) :])
        back_pointer = admin / "gitdir"
        if _metadata(back_pointer) != f"{mount}/.git":
            raise ValueError("Invalid worktree back pointer.")
        _replace_metadata(back_pointer, marker.as_posix())
        _replace_metadata(marker, f"gitdir: {admin.as_posix()}")
        self._runner(root.name)

    async def _create(self, args: Arguments) -> str:
        branch = _branch(argument_text(args, "branch"))
        base = _branch(argument_text(args, "base")) if "base" in args else "HEAD"
        slug = re.sub(r"[^a-z0-9-]", "-", branch.lower())[:42].strip("-") or "branch"
        name = f"worktree-{slug}-{sha256(branch.encode('utf-8')).hexdigest()[:12]}"
        root = await asyncio.to_thread(self._reserve, name)
        mount = f"/linked/{name}"
        try:
            _git_output(
                await self.primary._execute(
                    (
                        *self.primary._local,
                        "worktree",
                        "add",
                        "--quiet",
                        "-b",
                        branch,
                        "--",
                        mount,
                        base,
                    ),
                    writable=True,
                    mounts=((root, mount),),
                )
            )
            await asyncio.to_thread(self._finish, root, mount)
        except (OSError, ValueError):
            try:
                await asyncio.to_thread(root.rmdir)
            except OSError:
                pass
            raise
        return name

    async def _perform(
        self, name: str, args: Arguments, origin: str | None, *, approved_target: str | None
    ) -> dict[str, JsonValue]:
        async with self._lock:
            try:
                if name != "git_worktree":
                    runner = await asyncio.to_thread(self._runner, self.active)
                    return await runner._perform(
                        name, args, origin, approved_target=approved_target
                    )
                operation = argument_text(args, "operation")
                if operation == "list":
                    return await asyncio.to_thread(self._list)
                if operation == "create":
                    selected = await self._create(args)
                elif operation == "select":
                    selected = argument_text(args, "name")
                else:
                    raise CapabilityError("invalid_arguments", "Unknown worktree operation.")
                runner = await asyncio.to_thread(self._runner, selected)
                detail = await asyncio.to_thread(self._detail, selected, runner)
                self.active = selected
                return {"active": selected, "branch": detail["branch"], "path": detail["path"]}
            except CapabilityError:
                raise
            except (OSError, ValueError):
                raise CapabilityError(
                    "git_workspace_unavailable", "Рабочая копия Git недоступна."
                ) from None

    def tool(
        self,
        binding: WorkspaceBinding,
        origin: str | None,
        name: str = "git_worktree",
        *,
        approved_target: str | None = None,
    ) -> Tool:
        async def execute(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
            return await self._perform(name, args, origin, approved_target=approved_target)

        return _git_tool(name, execute, binding, origin=origin)


@dataclass
class GitClones:
    """Keep local clones under the owner's workspace and select them by GitHub name."""

    docker: Path
    image: str
    workspace: Path
    token: str | None = field(repr=False)
    publish: bool = False
    author: tuple[str, str] | None = None
    active: str | None = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _worktrees: dict[str, GitWorktrees] = field(default_factory=dict, init=False, repr=False)

    @property
    def active_root(self) -> Path | None:
        if self.active is None:
            return None
        storage = self._worktrees.get(self.active.casefold())
        if storage is not None:
            return storage.active_root
        return self._local_checkout(self.active).root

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

    async def _repository_worktrees(self, repository: str) -> GitWorktrees:
        runner = await self._checkout(repository)
        key = repository.casefold()
        if key not in self._worktrees:
            self._worktrees[key] = GitWorktrees(runner)
        return self._worktrees[key]

    async def overview(self, repository: str) -> str:
        async with self._lock:
            worktrees = await self._repository_worktrees(repository)
            return await worktrees.overview()

    @staticmethod
    def _publish_clone(candidate: Path, destination: Path) -> None:
        if not _ordinary_directory(candidate / ".git"):
            raise CapabilityError("git_clone_failed", "Git не создал рабочую копию.")
        if os.path.lexists(destination):
            raise CapabilityError("git_clone_conflict", "Папка репозитория уже занята.")
        candidate.rename(destination)

    async def _clone_repository(self, repository: str) -> dict[str, JsonValue]:
        """Prepare a clone while holding the collection lock."""
        collection = await asyncio.to_thread(self._collection)
        destination = self._destination(collection, repository)
        existing = await asyncio.to_thread(os.path.lexists, destination)
        if existing:
            await self._checkout(repository)
        else:
            temporary = await asyncio.to_thread(TemporaryDirectory, prefix="clone-", dir=collection)
            try:
                candidate = await asyncio.to_thread(Path(temporary.name).resolve, strict=True)
                if candidate.parent != collection or destination.parent != collection:
                    raise CapabilityError("git_workspace_unavailable", "Папка клона недоступна.")
                _git_output(
                    await _run_git_container(
                        self.docker,
                        self.image,
                        candidate,
                        (
                            "python3",
                            "/usr/local/lib/assistant/git_transfer.py",
                            "clone",
                            f"https://github.com/{repository}.git",
                        ),
                        writable=True,
                        network=True,
                        token=self.token,
                    )
                )
                await asyncio.to_thread(self._publish_clone, candidate, destination)
            finally:
                await asyncio.to_thread(temporary.cleanup)
        return {
            "repository": repository,
            "path": str(destination.relative_to(self.workspace)),
            "already_cloned": existing,
        }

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
                result = await self._clone_repository(approved_repository)
                self.active = approved_repository
                return result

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
                try:
                    worktrees = await self._repository_worktrees(repository)
                except CapabilityError as exc:
                    if (
                        exc.code != "git_checkout_required"
                        or name != "git_create_branch"
                        or approved_repository is None
                    ):
                        raise
                    _branch(argument_text(args, "branch"))
                    await self._clone_repository(repository)
                    worktrees = await self._repository_worktrees(repository)
                result = await worktrees._perform(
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
    mounts: tuple[tuple[Path, str], ...] = (),
) -> _DockerResult:
    if not root.is_absolute() or any(char in str(root) for char in ',\r\n"'):
        raise CapabilityError("git_workspace_unavailable", "Некорректный путь для монтирования.")
    name = f"ai-assistant-git-{uuid4().hex}"
    uid = getattr(os, "getuid", lambda: 65532)()
    gid = getattr(os, "getgid", lambda: 65532)()
    user = f"{uid}:{gid}"
    mount = f"type=bind,source={root},target=/repo"
    mount_flags: list[str] = []
    for path, target in mounts:
        if not path.is_absolute() or any(char in str(path) for char in ',\r\n"'):
            raise CapabilityError(
                "git_workspace_unavailable", "Некорректный путь для монтирования."
            )
        extra_mount = f"type=bind,source={path},target={target}"
        mount_flags += ["--mount", extra_mount if writable else f"{extra_mount},readonly"]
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
                *mount_flags,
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
