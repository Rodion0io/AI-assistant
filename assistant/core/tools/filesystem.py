"""Bound workspace tools. All filesystem I/O belongs to WorkspaceExecutor."""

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
    FileMutationResult,
    FileSnapshot,
    FileWriteMode,
    JsonValue,
    OperationError,
    TextEdit,
    ToolContext,
    ToolDefinition,
    ToolExecutionError,
    ToolResult,
    WorkspaceAccessError,
    WorkspaceBinding,
    WorkspaceExecutor,
    WorkspaceWritePermission,
    WritableWorkspaceExecutor,
)

_MAX_PATH_CHARS = 4096
_ERRORS = {
    "file_exists": "Workspace file already exists.",
    "file_conflict": "File revision changed; read a new snapshot before proceeding.",
    "edit_not_found": "Text fragment was not found.",
    "edit_ambiguous": "Text fragment must have exactly one match.",
    "write_limit": "Content exceeds the configured UTF-8 byte limit.",
    "write_not_allowed": "File modification is not authorized for this path and run.",
    "snapshot_unsupported": "Workspace executor does not support revision snapshots.",
    "unsupported_encoding": "Only strict UTF-8 text is supported.",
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

    def instruction_directory(self, arguments: Mapping[str, JsonValue]) -> str:
        path = _path(arguments.get("path", "."))
        return str(PurePosixPath(path).parent)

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
        except FileExistsError:
            code = "file_exists"
        except UnicodeError:
            code = "unsupported_encoding"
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
                "include_revision": {
                    "type": "boolean",
                    "default": False,
                    "description": "Return JSON content/revision from a coherent UTF-8 snapshot.",
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": self._max_output_chars,
                    "default": self._max_output_chars,
                },
            },
            path_required=True,
        )

    async def _run(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        path = _path(arguments.get("path"))
        maximum = _limit(arguments, "max_chars", self._max_output_chars)
        include_revision = arguments.get("include_revision", False)
        if not isinstance(include_revision, bool):
            raise _failure("invalid_arguments")
        if include_revision:
            if not isinstance(self._executor, WritableWorkspaceExecutor):
                raise _failure("snapshot_unsupported")
            await self._checkpoint(context)
            snapshot = await self._executor.read_file_snapshot(path, max_bytes=maximum * 4)
            self._scope(context)
            if not isinstance(snapshot, FileSnapshot) or not _revision(snapshot.revision):
                raise _failure("executor_protocol_error")
            if len(snapshot.content) > maximum:
                raise _failure("file_too_large")
            content = _dump(
                {
                    "path": path,
                    "content": snapshot.content,
                    "revision": snapshot.revision,
                    "encoding": snapshot.encoding,
                }
            )
            if len(content) > self._max_output_chars:
                raise _failure("tool_output_limit")
            return ToolResult(context.tool_call_id, True, content)
        await self._checkpoint(context)
        content = await self._executor.read_file(path)
        self._scope(context)
        if not isinstance(content, str):
            raise _failure("executor_protocol_error")
        if len(content) > maximum:
            raise _failure("file_too_large")
        return ToolResult(context.tool_call_id, True, content)


class ListDirectoryTool(_WorkspaceTool):
    def instruction_directory(self, arguments: Mapping[str, JsonValue]) -> str:
        return _path(arguments.get("path", "."))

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


def _revision(value: object) -> bool:
    # Opaque URL-safe token, deliberately excludes paths and control characters.
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 256
        and all(char.isascii() and (char.isalnum() or char in "_-") for char in value)
    )


def _text_size(value: object, maximum: int) -> str:
    if not isinstance(value, str):
        raise _failure("invalid_arguments")
    if len(value) > maximum or len(value.encode("utf-8", errors="strict")) > maximum:
        raise _failure("write_limit")
    return value


class _MutationTool(_WorkspaceTool):
    def __init__(
        self,
        executor: WritableWorkspaceExecutor,
        *,
        permission: WorkspaceWritePermission | None = None,
        max_bytes: int = 128_000,
    ) -> None:
        super().__init__(executor)
        self._writer = executor
        self._max_bytes = _positive(max_bytes)
        if permission is not None:
            if not isinstance(permission, WorkspaceWritePermission):
                raise ValueError("permission must be a trusted workspace grant")
            if permission.binding != self._binding:
                raise WorkspaceAccessError(_error("workspace_scope_mismatch"))
            if any(_path(path) != path or path == "." for path in permission.paths):
                raise ValueError("permission paths must be canonical workspace file paths")
        self._permission = permission

    def _authorize(self, path: str, context: ToolContext) -> None:
        self._scope(context)
        grant = self._permission
        if grant is None or grant.binding != self._binding or path not in grant.paths:
            raise _failure("write_not_allowed")

    def _mutation_definition(
        self,
        name: str,
        description: str,
        properties: dict[str, JsonValue],
        required: list[str],
    ) -> ToolDefinition:
        definition = self._definition(name, description, properties, path_required=True)
        schema = dict(definition.input_schema)
        schema["required"] = ["path", *required]
        return replace(definition, input_schema=schema)

    def _result(
        self,
        result: FileMutationResult,
        path: str,
        context: ToolContext,
        *,
        created: bool,
    ) -> ToolResult:
        self._scope(context)
        if (
            not isinstance(result, FileMutationResult)
            or result.path != path
            or result.created != created
            or not _revision(result.revision)
            or result.bytes_written > self._max_bytes
        ):
            raise _failure("executor_protocol_error")
        return ToolResult(
            context.tool_call_id,
            True,
            _dump(
                {
                    "path": path,
                    "created": result.created,
                    "revision": result.revision,
                    "bytes_written": result.bytes_written,
                }
            ),
        )


class WriteFileTool(_MutationTool):
    @property
    def definition(self) -> ToolDefinition:
        return self._mutation_definition(
            "write_file",
            "Create a UTF-8 workspace file or explicitly replace it with a revision check. "
            "Requires separate trusted authorization; no implicit overwrite or retries.",
            {
                "content": {
                    "type": "string",
                    "maxLength": self._max_bytes,
                    "description": f"UTF-8 text: at most {self._max_bytes} bytes.",
                },
                "mode": {"enum": ["create", "replace"]},
                "expected_revision": {
                    "type": "string",
                    "pattern": "^[A-Za-z0-9_-]{1,256}$",
                    "description": "Token from read_file(include_revision=true) or a mutation.",
                },
            },
            ["content", "mode"],
        )

    async def _run(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        path = _path(arguments.get("path"))
        self._authorize(path, context)
        content = _text_size(arguments.get("content"), self._max_bytes)
        mode = arguments.get("mode")
        revision = arguments.get("expected_revision")
        if mode not in ("create", "replace"):
            raise _failure("invalid_arguments")
        if (mode == "create" and "expected_revision" in arguments) or (
            mode == "replace" and not _revision(revision)
        ):
            raise _failure("invalid_arguments")
        # Narrowing is explicit: model-provided data is never a permission grant.
        expected = revision if isinstance(revision, str) else None
        await self._checkpoint(context)
        self._authorize(path, context)
        result = await self._writer.write_file(
            path,
            content,
            mode=FileWriteMode(mode),
            expected_revision=expected,
            max_bytes=self._max_bytes,
        )
        return self._result(result, path, context, created=mode == "create")


class EditFileTool(_MutationTool):
    @property
    def definition(self) -> ToolDefinition:
        return self._mutation_definition(
            "edit_file",
            "Replace exactly one literal UTF-8 text fragment in an existing workspace file. "
            "Requires a snapshot revision and trusted authorization. No fuzzy matching or retries.",
            {
                "old_text": {"type": "string", "minLength": 1, "maxLength": self._max_bytes},
                "new_text": {"type": "string", "maxLength": self._max_bytes},
                "expected_revision": {
                    "type": "string",
                    "pattern": "^[A-Za-z0-9_-]{1,256}$",
                    "description": "Token from read_file(include_revision=true) or a mutation.",
                },
            },
            ["old_text", "new_text", "expected_revision"],
        )

    async def _run(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        path = _path(arguments.get("path"))
        self._authorize(path, context)
        old = _text_size(arguments.get("old_text"), self._max_bytes)
        new = _text_size(arguments.get("new_text"), self._max_bytes)
        revision = arguments.get("expected_revision")
        if not old or not _revision(revision) or not isinstance(revision, str):
            raise _failure("invalid_arguments")
        await self._checkpoint(context)
        self._authorize(path, context)
        result = await self._writer.edit_file(
            path,
            TextEdit(old, new),
            expected_revision=revision,
            max_bytes=self._max_bytes,
        )
        return self._result(result, path, context, created=False)
