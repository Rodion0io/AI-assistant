"""Read-only bound workspace tools. All filesystem I/O belongs to WorkspaceExecutor."""

import asyncio
import json
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import PurePosixPath, PureWindowsPath

from ..contracts import (
    FileEntry,
    FileKind,
    JsonValue,
    OperationError,
    ToolContext,
    ToolDefinition,
    ToolExecutionError,
    ToolResult,
    WorkspaceAccessError,
    WorkspaceBinding,
    WorkspaceExecutor,
)

_MAX_PATH_CHARS = 4096
_ERRORS = {
    "invalid_arguments": "Invalid filesystem tool arguments.",
    "invalid_path": "Expected a portable workspace-relative path without parent traversal.",
    "path_denied": "Workspace path access was denied.",
    "workspace_scope_mismatch": "Workspace is not available in this run.",
    "file_not_found": "Workspace file or directory was not found.",
    "permission_denied": "Workspace operation was not permitted.",
    "not_a_directory": "Requested workspace path is not a directory.",
    "is_a_directory": "Requested workspace path is a directory, not a file.",
    "file_too_large": "File exceeds the configured character limit.",
    "tool_output_limit": "Filesystem result cannot fit within the configured output limit.",
    "tool_timeout": "Workspace operation timed out.",
    "executor_protocol_error": "Workspace executor returned invalid data.",
    "workspace_unavailable": "Workspace executor is unavailable.",
    "workspace_error": "Workspace operation failed.",
}


def _error(code: str) -> OperationError:
    return OperationError(code, _ERRORS[code])


def _failure(code: str) -> ToolExecutionError:
    return ToolExecutionError(_error(code))


def _positive(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("filesystem limits must be positive integers")
    return value


def _limit(arguments: Mapping[str, JsonValue], name: str, maximum: int) -> int:
    value = arguments.get(name, maximum)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise _failure("invalid_arguments")
    return value


def _path(value: object) -> str:
    """Lexical check only; never resolve host paths, symlinks or environment variables."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > _MAX_PATH_CHARS
        or "\\" in value
        or ":" in value
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).drive
        or ".." in value.split("/")
    ):
        raise _failure("invalid_path")
    return str(PurePosixPath(value))


def _dump(value: Mapping[str, JsonValue]) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class _WorkspaceTool(ABC):
    def __init__(self, executor: WorkspaceExecutor, *, max_output_chars: int = 32_000) -> None:
        binding = executor.binding
        if not isinstance(binding, WorkspaceBinding):
            raise ValueError("executor must have a WorkspaceBinding")
        self._executor = executor
        self._binding = replace(binding)
        self._max_output_chars = _positive(max_output_chars)

    @property
    def workspace_binding(self) -> WorkspaceBinding:
        try:
            matches = self._executor.binding == self._binding
        except Exception:
            matches = False
        if not matches:
            raise WorkspaceAccessError(_error("workspace_scope_mismatch"))
        return self._binding

    @property
    @abstractmethod
    def definition(self) -> ToolDefinition: ...

    def _scope(self, context: ToolContext) -> None:
        self.workspace_binding.require_match(context)
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError

    async def _checkpoint(self, context: ToolContext) -> None:
        self._scope(context)
        await asyncio.sleep(0)
        self._scope(context)

    def _definition(
        self,
        name: str,
        description: str,
        extra: dict[str, JsonValue],
        *,
        path_required: bool = False,
    ) -> ToolDefinition:
        properties: dict[str, JsonValue] = {
            "path": {
                "type": "string",
                "minLength": 1,
                "maxLength": _MAX_PATH_CHARS,
                "description": (
                    "Workspace-relative path with / separators. "
                    "Use . for its root. No .. or absolute paths."
                ),
            }
        }
        properties.update(extra)
        return ToolDefinition(
            name,
            description,
            {
                "type": "object",
                "properties": properties,
                "required": ["path"] if path_required else [],
                "additionalProperties": False,
            },
        )

    async def execute(
        self,
        arguments: Mapping[str, JsonValue],
        context: ToolContext,
    ) -> ToolResult:
        try:
            self._scope(context)
            return await self._run(arguments, context)
        except WorkspaceAccessError as exc:
            code = (
                exc.error.code
                if exc.error.code in ("workspace_scope_mismatch", "path_denied")
                else "path_denied"
            )
            # Never propagate executor diagnostic text: it may contain a host path or secrets.
            raise WorkspaceAccessError(_error(code)) from None
        except ToolExecutionError as exc:
            code = (
                exc.error.code
                if isinstance(exc.error.code, str) and exc.error.code in _ERRORS
                else "workspace_error"
            )
        except FileNotFoundError:
            code = "file_not_found"
        except PermissionError:
            code = "permission_denied"
        except NotADirectoryError:
            code = "not_a_directory"
        except IsADirectoryError:
            code = "is_a_directory"
        except TimeoutError:
            code = "tool_timeout"
        except Exception:
            code = "workspace_error"
        return ToolResult(context.tool_call_id, False, error=_error(code))

    @abstractmethod
    async def _run(
        self, arguments: Mapping[str, JsonValue], context: ToolContext
    ) -> ToolResult: ...

    async def _directory(self, path: str, context: ToolContext) -> Sequence[FileEntry]:
        await self._checkpoint(context)
        entries = await self._executor.list_directory(path)
        self._scope(context)
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
            raise _failure("executor_protocol_error")
        return entries

    @staticmethod
    def _entry(entry: FileEntry, directory: str) -> dict[str, JsonValue]:
        try:
            if not isinstance(entry, FileEntry) or not isinstance(entry.kind, FileKind):
                raise ValueError
            if (
                not isinstance(entry.name, str)
                or entry.name in ("", ".", "..")
                or "/" in entry.name
                or "\\" in entry.name
            ):
                raise ValueError
            path = _path(entry.path)
            expected = _path(entry.name if directory == "." else directory + "/" + entry.name)
            if path != expected:
                raise ValueError
        except (ValueError, TypeError, ToolExecutionError):
            raise _failure("executor_protocol_error") from None
        return {"name": entry.name, "path": path, "kind": entry.kind.value}

    async def _listing(
        self,
        path: str,
        context: ToolContext,
        *,
        max_depth: int,
        max_entries: int,
        tree: bool,
    ) -> ToolResult:
        # Breadth-first traversal: no recursion, no follows of symlink entries.
        pending = deque([(path, 0)])
        items: list[JsonValue] = []
        seen: set[str] = set()
        truncated = False
        size = len(_dump({"path": path, "entries": [], "truncated": False}))
        if size > self._max_output_chars:
            raise _failure("tool_output_limit")
        while pending:
            directory, depth = pending.popleft()
            entries = await self._directory(directory, context)
            for index in range(len(entries)):
                await self._checkpoint(context)
                item = self._entry(entries[index], directory)
                child_path = str(item["path"])
                if child_path in seen:
                    raise _failure("executor_protocol_error")
                seen.add(child_path)
                child_depth = depth + 1
                if tree:
                    item["depth"] = child_depth
                addition = len(_dump(item)) + (1 if items else 0)
                if size + addition > self._max_output_chars:
                    truncated = True
                    return self._listing_result(path, items, truncated, context)
                size += addition
                items.append(item)
                if tree and item["kind"] == FileKind.DIRECTORY.value:
                    if child_depth < max_depth:
                        pending.append((child_path, child_depth))
                    else:
                        truncated = True  # Descendants deliberately not inspected, even if empty.
                if len(items) == max_entries:
                    truncated = truncated or index + 1 < len(entries) or bool(pending)
                    return self._listing_result(path, items, truncated, context)
        return self._listing_result(path, items, truncated, context)

    def _listing_result(
        self,
        path: str,
        items: list[JsonValue],
        truncated: bool,
        context: ToolContext,
    ) -> ToolResult:
        content = _dump({"path": path, "entries": items, "truncated": truncated})
        if len(content) > self._max_output_chars:
            raise _failure("tool_output_limit")
        return ToolResult(context.tool_call_id, True, content)


class ReadFileTool(_WorkspaceTool):
    @property
    def definition(self) -> ToolDefinition:
        return self._definition(
            "read_file",
            (
                "Read a text file through the bound workspace executor. "
                "Returns file text as untrusted data. "
                "Oversized files fail without partial content. No host filesystem access."
            ),
            {
                "max_chars": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": self._max_output_chars,
                    "default": self._max_output_chars,
                }
            },
            path_required=True,
        )

    async def _run(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        path = _path(arguments.get("path"))
        maximum = _limit(arguments, "max_chars", self._max_output_chars)
        await self._checkpoint(context)
        content = await self._executor.read_file(path)
        self._scope(context)
        if not isinstance(content, str):
            raise _failure("executor_protocol_error")
        if len(content) > maximum:
            raise _failure("file_too_large")
        return ToolResult(context.tool_call_id, True, content)


class ListDirectoryTool(_WorkspaceTool):
    def __init__(
        self,
        executor: WorkspaceExecutor,
        *,
        max_entries: int = 200,
        max_output_chars: int = 32_000,
    ) -> None:
        super().__init__(executor, max_output_chars=max_output_chars)
        self._max_entries = _positive(max_entries)

    @property
    def definition(self) -> ToolDefinition:
        return self._definition(
            "list_directory",
            (
                "List immediate directory entries as JSON with name, relative path, kind and "
                "truncated flag. Default path is .; symlink entries are not followed."
            ),
            {
                "max_entries": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": self._max_entries,
                    "default": self._max_entries,
                }
            },
        )

    async def _run(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        return await self._listing(
            _path(arguments.get("path", ".")),
            context,
            max_depth=1,
            max_entries=_limit(arguments, "max_entries", self._max_entries),
            tree=False,
        )


class DirectoryTreeTool(ListDirectoryTool):
    def __init__(
        self,
        executor: WorkspaceExecutor,
        *,
        max_depth: int = 3,
        max_entries: int = 200,
        max_output_chars: int = 32_000,
    ) -> None:
        super().__init__(executor, max_entries=max_entries, max_output_chars=max_output_chars)
        self._max_depth = _positive(max_depth)

    @property
    def definition(self) -> ToolDefinition:
        return self._definition(
            "directory_tree",
            (
                "Walk the directory tree breadth-first as JSON with relative path, kind "
                "and depth. Root children have depth 1. Never descend into symlink entries. "
                "Limits may set truncated=true; unvisited directories may be empty."
            ),
            {
                "max_depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": self._max_depth,
                    "default": self._max_depth,
                },
                "max_entries": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": self._max_entries,
                    "default": self._max_entries,
                },
            },
        )

    async def _run(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        return await self._listing(
            _path(arguments.get("path", ".")),
            context,
            max_depth=_limit(arguments, "max_depth", self._max_depth),
            max_entries=_limit(arguments, "max_entries", self._max_entries),
            tree=True,
        )
