"""Bound, per-run AGENTS.md snapshots; no host filesystem access."""

import asyncio
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import PurePosixPath, PureWindowsPath

from ..contracts import (
    AgentRequest,
    OperationError,
    ToolExecutionError,
    WorkspaceAccessError,
    WorkspaceExecutor,
)


class InstructionError(Exception):
    """Safe instruction failure: the corresponding operation must not execute."""

    def __init__(self, code: str = "instructions_unavailable") -> None:
        self.error = OperationError(code, "Applicable workspace instructions could not be loaded.")
        super().__init__(self.error.message)


def relative_directory(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 4096
        or "\\" in value
        or ":" in value
        or ".." in value.split("/")
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).drive
    ):
        raise ValueError("Expected a relative workspace directory without parent traversal.")
    return str(PurePosixPath(value))


@dataclass(frozen=True, slots=True)
class WorkspaceInstruction:
    source_path: str
    scope_directory: str
    content: str


class AgentsLoader:
    def __init__(
        self,
        executor: WorkspaceExecutor,
        *,
        max_file_chars: int = 32_000,
        max_total_chars: int = 128_000,
        max_depth: int = 32,
        max_cached_files: int = 256,
        timeout_s: float = 10,
    ) -> None:
        for value in (max_file_chars, max_total_chars, max_depth, max_cached_files):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Instruction limits must be positive integers.")
        if isinstance(timeout_s, bool) or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Instruction timeout must be finite and positive.")
        self.executor = executor
        self.binding = replace(executor.binding)
        self.max_file_chars = max_file_chars
        self.max_total_chars = max_total_chars
        self.max_depth = max_depth
        self.max_cached_files = max_cached_files
        self.timeout_s = timeout_s

    def new_session(self, request: AgentRequest) -> "AgentsSession":
        self.binding.require_match(request)
        return AgentsSession(self, replace(request))


class AgentsSession:
    """Lazy positive/negative snapshots, never shared across run invocations."""

    def __init__(self, loader: AgentsLoader, request: AgentRequest) -> None:
        self._loader = loader
        self._request = request
        self._cache: dict[str, WorkspaceInstruction | None] = {}
        self._cached_chars = 0

    def _scope(self) -> None:
        loader = self._loader
        try:
            matches = loader.executor.binding == loader.binding
        except Exception:
            matches = False
        if not matches:
            raise WorkspaceAccessError(
                OperationError(
                    "workspace_scope_mismatch", "Workspace is not available in this run."
                )
            )
        loader.binding.require_match(self._request)

    def invalidate(self, source_path: str) -> None:
        old = self._cache.pop(source_path, None)
        if old is not None:
            self._cached_chars -= len(old.content)

    def invalidate_all(self) -> None:
        """Discard every source after an operation with unknown filesystem effects."""
        self._cache.clear()
        self._cached_chars = 0

    async def load(self, target_directory: str) -> tuple[WorkspaceInstruction, ...]:
        self._scope()
        try:
            target = relative_directory(target_directory)
            parts = () if target == "." else PurePosixPath(target).parts
            if len(parts) > self._loader.max_depth:
                raise InstructionError("instructions_limit")
            async with asyncio.timeout(self._loader.timeout_s):
                result: list[WorkspaceInstruction] = []
                total = 0
                for depth in range(len(parts) + 1):
                    await asyncio.sleep(0)
                    self._scope()
                    directory = "/".join(parts[:depth]) or "."
                    path = "AGENTS.md" if directory == "." else directory + "/AGENTS.md"
                    if path not in self._cache:
                        if len(self._cache) >= self._loader.max_cached_files:
                            raise InstructionError("instructions_limit")
                        entry = await self._read(path, directory)
                        size = len(entry.content) if entry is not None else 0
                        if self._cached_chars + size > self._loader.max_total_chars:
                            raise InstructionError("instructions_limit")
                        self._cache[path] = entry
                        self._cached_chars += size
                    entry = self._cache[path]
                    if entry is not None:
                        total += len(entry.content)
                        if total > self._loader.max_total_chars:
                            raise InstructionError("instructions_limit")
                        result.append(entry)
                self._scope()
                return tuple(result)
        except WorkspaceAccessError as exc:
            code = (
                "workspace_scope_mismatch"
                if exc.error.code == "workspace_scope_mismatch"
                else "path_denied"
            )
            raise WorkspaceAccessError(
                OperationError(code, "Workspace instruction access was denied.")
            ) from None
        except InstructionError:
            raise
        except TimeoutError:
            raise InstructionError("instructions_timeout") from None
        except Exception:
            raise InstructionError() from None

    async def _read(self, path: str, directory: str) -> WorkspaceInstruction | None:
        self._scope()
        try:
            content = await self._loader.executor.read_file(path)
        except FileNotFoundError:
            self._scope()
            return None
        except WorkspaceAccessError:
            raise
        except ToolExecutionError as exc:
            self._scope()
            if not isinstance(exc, WorkspaceAccessError) and exc.error.code == "file_not_found":
                return None
            raise InstructionError() from None
        self._scope()
        if not isinstance(content, str):
            raise InstructionError()
        if len(content) > self._loader.max_file_chars:
            raise InstructionError("instructions_limit")
        return WorkspaceInstruction(path, directory, content)
