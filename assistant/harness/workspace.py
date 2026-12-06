"""Observe UTF-8 files in the local owner's selected, read-only host workspace."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path, PureWindowsPath

from assistant.core import (
    FileEntry,
    FileKind,
    OperationError,
    ToolExecutionError,
    WorkspaceAccessError,
    WorkspaceBinding,
)

_MAX_BYTES = 128_000
_MAX_WATCHED = 8
_MAX_ENTRIES = 2_000
_REPARSE_POINT = 0x400

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _create = _kernel.CreateFileW
    _create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _create.restype = wintypes.HANDLE
    _close = _kernel.CloseHandle
    _close.argtypes = [wintypes.HANDLE]
    _close.restype = wintypes.BOOL


def _denied() -> WorkspaceAccessError:
    return WorkspaceAccessError(OperationError("path_denied", "Workspace access denied."))


def _conflict() -> ToolExecutionError:
    return ToolExecutionError(OperationError("file_conflict", "File changed during reading."))


def _posix_flags(*names: str) -> int:
    flags = os.O_RDONLY
    for name in names:
        value = getattr(os, name, None)
        if not isinstance(value, int):
            raise _denied()
        flags |= value
    return flags


def _parts(path: str) -> tuple[str, ...]:
    if path == ".":
        return ()
    parts = tuple(path.split("/"))
    if (
        not parts
        or len(path) > 4096
        or any(
            not part
            or part in (".", "..")
            or part.endswith((".", " "))
            or PureWindowsPath(part).is_reserved()
            or any(c in '<>:"\\|?*' or ord(c) < 32 or ord(c) == 127 for c in part)
            for part in parts
        )
    ):
        raise _denied()
    return parts


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
    )


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _revision(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (*_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read(fd: int) -> tuple[str, str, os.stat_result]:
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or _linked(before):
        raise _denied()
    if before.st_size > _MAX_BYTES:
        raise ToolExecutionError(OperationError("file_too_large", "File exceeds workspace limit."))
    with open(fd, "rb", closefd=False) as stream:
        content = stream.read(_MAX_BYTES + 1)
    if len(content) > _MAX_BYTES:
        raise ToolExecutionError(OperationError("file_too_large", "File exceeds workspace limit."))
    after = os.fstat(fd)
    if _revision(before) != _revision(after) or after.st_nlink != 1:
        raise _conflict()
    digest = hashlib.sha256(repr(_revision(after)).encode("ascii") + content).hexdigest()
    return content.decode("utf-8", errors="strict"), digest, after


@contextmanager
def _pin_windows(path: Path, *, directory: bool) -> Iterator[os.stat_result]:
    native = str(path)
    if not native.startswith("\\\\"):
        native = "\\\\?\\" + native
    access = 0x80 if directory else 0x80000000
    share = 0x3 if directory else 0x1
    handle = _create(native, access, share, None, 3, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error in (32, 33):
            raise _conflict()
        raise ctypes.WinError(error)
    try:
        info = path.lstat()
        if _linked(info):
            raise _denied()
        if directory and not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError
        yield info
    finally:
        _close(handle)


class WorkspaceRoot:
    """Trusted folder and the most recent reads in one local CLI session."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve(strict=True)
        info = self.path.lstat()
        if not stat.S_ISDIR(info.st_mode) or _linked(info):
            raise ValueError("Рабочая папка должна быть обычным каталогом.")
        self._id = _identity(info)
        self.revisions: dict[str, str] = {}

    @contextmanager
    def _directory(self, parts: tuple[str, ...]) -> Iterator[int | Path]:
        with ExitStack() as stack:
            if os.name == "nt":
                current = Path(self.path.anchor)
                info = stack.enter_context(_pin_windows(current, directory=True))
                for part in self.path.parts[1:]:
                    current /= part
                    info = stack.enter_context(_pin_windows(current, directory=True))
                if _identity(info) != self._id:
                    raise _denied()
                for part in parts:
                    current /= part
                    stack.enter_context(_pin_windows(current, directory=True))
                yield current
            else:
                flags = _posix_flags("O_DIRECTORY", "O_NOFOLLOW")
                fd = os.open(self.path, flags)
                stack.callback(os.close, fd)
                if _identity(os.fstat(fd)) != self._id:
                    raise _denied()
                for part in parts:
                    fd = os.open(part, flags, dir_fd=fd)
                    stack.callback(os.close, fd)
                yield fd

    def snapshot(self, path: str) -> tuple[str, str]:
        parts = _parts(path)
        if not parts:
            raise IsADirectoryError
        with self._directory(parts[:-1]) as parent, ExitStack() as stack:
            if isinstance(parent, Path):
                file_path = parent / parts[-1]
                pinned = stack.enter_context(_pin_windows(file_path, directory=False))
                if not stat.S_ISREG(pinned.st_mode) or pinned.st_nlink != 1:
                    raise _denied()
                stream = stack.enter_context(file_path.open("rb"))
                content, revision, info = _read(stream.fileno())
                if _identity(info) != _identity(pinned):
                    raise _conflict()
            else:
                try:
                    fd = os.open(
                        parts[-1],
                        _posix_flags("O_NOFOLLOW", "O_NONBLOCK"),
                        dir_fd=parent,
                    )
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise _denied() from None
                    raise
                stack.callback(os.close, fd)
                content, revision, info = _read(fd)
                current = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                if _revision(info) != _revision(current):
                    raise _conflict()
        return content, revision

    def list_directory(self, path: str) -> list[FileEntry]:
        parts = _parts(path)
        results = []
        with self._directory(parts) as directory, os.scandir(directory) as entries:
            for index, entry in enumerate(entries):
                if index >= _MAX_ENTRIES:
                    raise ToolExecutionError(
                        OperationError("tool_output_limit", "Directory exceeds workspace limit.")
                    )
                try:
                    _parts(entry.name)
                    info = entry.stat(follow_symlinks=False)
                except (WorkspaceAccessError, FileNotFoundError):
                    continue
                if _linked(info):
                    kind = FileKind.SYMLINK
                elif stat.S_ISDIR(info.st_mode):
                    kind = FileKind.DIRECTORY
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    kind = FileKind.FILE
                else:
                    continue
                results.append(FileEntry(entry.name, "/".join((*parts, entry.name)), kind))
        return sorted(results, key=lambda entry: entry.name)

    def changes(self, revisions: dict[str, str]) -> dict[str, str | None]:
        changed: dict[str, str | None] = {}
        for path, previous in revisions.items():
            try:
                _, current = self.snapshot(path)
            except (OSError, UnicodeError, ToolExecutionError):
                changed[path] = None
                continue
            if previous != current:
                changed[path] = current
        return changed


class LiveWorkspace:
    """Per-run Core workspace executor. Files are observed across turns in the same CLI."""

    def __init__(self, binding: WorkspaceBinding, root: WorkspaceRoot) -> None:
        self._binding = binding
        self._root = root
        self._read_in_run: set[str] = set()

    @property
    def binding(self) -> WorkspaceBinding:
        return self._binding

    async def read_file(self, path: str) -> str:
        content, revision = await asyncio.to_thread(self._root.snapshot, path)
        self._root.revisions.pop(path, None)
        self._root.revisions[path] = revision
        self._read_in_run.add(path)
        if len(self._root.revisions) > _MAX_WATCHED:
            self._root.revisions.pop(next(iter(self._root.revisions)))
        return content

    async def list_directory(self, path: str) -> list[FileEntry]:
        return await asyncio.to_thread(self._root.list_directory, path)

    async def changed_paths(self, *, current_run: bool = False) -> tuple[str, ...]:
        revisions = {
            path: revision
            for path, revision in self._root.revisions.items()
            if not current_run or path in self._read_in_run
        }
        latest = await asyncio.to_thread(self._root.changes, revisions)
        return tuple(latest)
