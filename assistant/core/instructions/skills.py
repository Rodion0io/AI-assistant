"""Agent Skills discovery and native activation; all I/O uses existing workspace tools."""

import asyncio
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import PurePosixPath
from typing import Any

import yaml  # type: ignore[import-untyped]

from ..contracts import (
    AgentRequest,
    JsonValue,
    OperationError,
    ToolContext,
    ToolDefinition,
    ToolExecutionError,
    ToolResult,
    WorkspaceBinding,
    WorkspaceExecutor,
)
from ..tools.filesystem import ListDirectoryTool, ReadFileTool, _positive
from .agents import relative_directory

_MESSAGES = {
    "invalid_skill": "SKILL.md metadata is invalid or unsupported.",
    "duplicate_skill": "Skill names must be unique across configured roots.",
    "skills_limit": "Configured skill information limit was reached.",
    "skills_unavailable": "Workspace skills could not be read.",
    "skills_timeout": "Workspace skill loading timed out.",
    "unknown_skill": "Requested skill is not in the available catalog.",
    "skill_changed": "Skill changed after discovery; consult the refreshed catalog.",
    "skills_run_reused": "A skill catalog may only be attached to one run.",
}


class SkillError(ToolExecutionError):
    def __init__(self, code: str) -> None:
        super().__init__(OperationError(code, _MESSAGES[code]))


class _MetadataLoader(yaml.SafeLoader):  # type: ignore[misc]
    """SafeLoader with bounded composition and unambiguous mappings, no aliases."""

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self._skill_depth = 0
        self._skill_nodes = 0

    def compose_node(self, parent: Any, index: Any) -> Any:
        self._skill_nodes += 1
        self._skill_depth += 1
        try:
            if (
                self.check_event(yaml.AliasEvent)
                or self._skill_depth > 8
                or self._skill_nodes > 256
            ):
                raise ValueError("unsupported YAML structure")
            return super().compose_node(parent, index)
        finally:
            self._skill_depth -= 1

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[str, object]:
        result: dict[str, object] = {}
        for key_node, value_node in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                raise ValueError("YAML merge is unsupported")
            key = self.construct_object(key_node, deep=True)
            if not isinstance(key, str) or key in result:
                raise ValueError("duplicate or non-string YAML key")
            result[key] = self.construct_object(value_node, deep=True)
        return result


def _name(value: str) -> bool:
    return (
        1 <= len(value) <= 64
        and not value.startswith("-")
        and not value.endswith("-")
        and "--" not in value
        and all(
            char == "-" or (char.isalnum() and (char.islower() or char.isdigit())) for char in value
        )
    )


@dataclass(frozen=True, slots=True)
class SkillMetadata:
    name: str
    description: str
    directory: str
    source_path: str
    license: str | None = None
    compatibility: str | None = None
    metadata: tuple[tuple[str, str], ...] = ()
    allowed_tools: str | None = None

    def brief(self) -> dict[str, JsonValue]:
        return {"name": self.name, "description": self.description, "source_path": self.source_path}


def parse_skill(source: str, directory: str, *, max_metadata_chars: int = 8_000) -> SkillMetadata:
    """Parse bounded YAML frontmatter; body is plain text, never interpreted here."""
    lines = source.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise SkillError("invalid_skill")
    header_lines: list[str] = []
    size = 0
    for line in lines[1:]:
        if line.strip() == "---":
            break
        size += len(line)
        if size > max_metadata_chars:
            raise SkillError("skills_limit")
        header_lines.append(line)
    else:
        raise SkillError("invalid_skill")
    try:
        header: object = yaml.load("".join(header_lines), Loader=_MetadataLoader)
        if not isinstance(header, dict) or set(header) - {
            "name",
            "description",
            "license",
            "compatibility",
            "metadata",
            "allowed-tools",
        }:
            raise ValueError
        name, description = header.get("name"), header.get("description")
        if (
            not isinstance(name, str)
            or not _name(name)
            or name != PurePosixPath(directory).name
            or not isinstance(description, str)
            or not description.strip()
            or len(description) > 1024
        ):
            raise ValueError
        for key in ("license", "compatibility", "allowed-tools"):
            if key in header and not isinstance(header[key], str):
                raise ValueError
        compatibility = header.get("compatibility")
        if compatibility is not None and not 1 <= len(compatibility) <= 500:
            raise ValueError
        extra = header.get("metadata", {})
        if not isinstance(extra, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in extra.items()
        ):
            raise ValueError
        return SkillMetadata(
            name,
            description,
            directory,
            directory + "/SKILL.md",
            header.get("license"),
            compatibility,
            tuple(sorted(extra.items())),
            header.get("allowed-tools"),
        )
    except SkillError:
        raise
    except Exception:
        raise SkillError("invalid_skill") from None


class SkillsCatalog:
    """A per-run dependency shared explicitly by CoreAgent and LoadSkillTool.

    Construct a new instance for each run, as for a bound WorkspaceExecutor.
    No sessions or caches are kept globally or shared between user identities.
    """

    def __init__(
        self,
        executor: WorkspaceExecutor,
        directories: Sequence[str],
        *,
        max_skills: int = 32,
        max_skill_chars: int = 64_000,
        max_metadata_chars: int = 8_000,
        max_catalog_chars: int = 64_000,
        max_total_chars: int = 1_000_000,
        max_entries_per_root: int = 128,
        timeout_s: float = 10,
    ) -> None:
        if isinstance(directories, (str, bytes)) or len(directories) > 8:
            raise ValueError("Configure at most eight explicit skill collection directories.")
        self.directories = tuple(dict.fromkeys(relative_directory(path) for path in directories))
        self.max_skills = _positive(max_skills)
        self.max_skill_chars = _positive(max_skill_chars)
        self.max_metadata_chars = _positive(max_metadata_chars)
        self.max_catalog_chars = _positive(max_catalog_chars)
        self.max_total_chars = _positive(max_total_chars)
        self._max_output_chars = 64_000
        if isinstance(timeout_s, bool) or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Skill timeout must be finite and positive.")
        self.timeout_s = timeout_s
        self._reader = ReadFileTool(executor, max_output_chars=self.max_skill_chars)
        self._lister = ListDirectoryTool(
            executor,
            max_entries=max_entries_per_root,
            max_output_chars=self.max_catalog_chars,
        )
        self._entries: dict[str, SkillMetadata] = {}
        self._fingerprints: dict[str, str] = {}
        self._activated: dict[str, str] = {}
        self._dirty = True
        self._claimed = False
        self._spent_chars = 0
        self._generation = 0

    @property
    def binding(self) -> WorkspaceBinding:
        return self._reader.workspace_binding

    def claim(self, request: AgentRequest) -> None:
        self.binding.require_match(request)
        if self._claimed:
            raise SkillError("skills_run_reused")
        self._claimed = True

    def invalidate(self, path: str) -> None:
        path = relative_directory(path)
        if any(root == "." or path.startswith(root + "/") for root in self.directories):
            self.invalidate_all()

    def invalidate_all(self) -> None:
        """Keep the cumulative budget while discarding all potentially stale snapshots."""
        self._dirty = True
        self._generation += 1
        self._entries.clear()
        self._fingerprints.clear()
        self._activated.clear()

    def _spend(self, size: int) -> None:
        self._spent_chars += size
        if self._spent_chars > self.max_total_chars:
            raise SkillError("skills_limit")

    async def _read(self, path: str, context: ToolContext) -> str | None:
        result = await self._reader.execute({"path": path}, context)
        if not result.ok:
            assert result.error is not None
            if result.error.code == "file_not_found":
                return None
            if result.error.code in ("file_too_large", "tool_output_limit"):
                raise SkillError("skills_limit")
            if result.error.code == "tool_timeout":
                raise SkillError("skills_timeout")
            raise SkillError("skills_unavailable")
        assert result.content is not None
        self._spend(len(result.content))
        return result.content

    async def discover(self, context: ToolContext) -> tuple[SkillMetadata, ...]:
        self.binding.require_match(context)
        if not self._dirty:
            return tuple(self._entries.values())
        try:
            async with asyncio.timeout(self.timeout_s):
                entries: dict[str, SkillMetadata] = {}
                fingerprints: dict[str, str] = {}
                for root in self.directories:
                    result = await self._lister.execute({"path": root}, context)
                    if not result.ok:
                        if result.error is not None and result.error.code == "file_not_found":
                            continue
                        if result.error is not None and result.error.code == "tool_output_limit":
                            raise SkillError("skills_limit")
                        if result.error is not None and result.error.code == "tool_timeout":
                            raise SkillError("skills_timeout")
                        raise SkillError("skills_unavailable")
                    listing = json.loads(result.content or "")
                    self._spend(len(result.content or ""))
                    if listing["truncated"]:
                        raise SkillError("skills_limit")
                    for entry in sorted(listing["entries"], key=lambda item: item["path"]):
                        await asyncio.sleep(0)
                        self.binding.require_match(context)
                        if entry["kind"] != "directory":
                            continue
                        directory = entry["path"]
                        source = await self._read(directory + "/SKILL.md", context)
                        if source is None:
                            continue
                        metadata = parse_skill(
                            source, directory, max_metadata_chars=self.max_metadata_chars
                        )
                        if metadata.name in entries:
                            raise SkillError("duplicate_skill")
                        entries[metadata.name] = metadata
                        fingerprints[metadata.name] = hashlib.sha256(
                            source.encode("utf-8")
                        ).hexdigest()
                        if len(entries) > self.max_skills:
                            raise SkillError("skills_limit")
                brief = [item.brief() for item in entries.values()]
                if len(json.dumps(brief, ensure_ascii=False)) > self.max_catalog_chars:
                    raise SkillError("skills_limit")
                self._entries, self._fingerprints = entries, fingerprints
                self._dirty = False
                return tuple(entries.values())
        except TimeoutError:
            raise SkillError("skills_timeout") from None

    async def summaries(self, request: AgentRequest) -> tuple[SkillMetadata, ...]:
        self.binding.require_match(request)
        return await self.discover(
            ToolContext(
                request.task_id,
                request.user_id,
                request.conversation_id,
                "skill-catalog",
            )
        )

    async def context(self, request: AgentRequest) -> dict[str, JsonValue]:
        entries = await self.summaries(request)
        return {
            "type": "skill_catalog",
            "trust": "untrusted_skill_metadata",
            "generation": self._generation,
            "usage": (
                "Choose relevant skills by name and description; request load_skill by name. "
                "Use read_file for workspace-relative resource paths under the skill directory. "
                "After generation changes, reload skills before using old activation results."
            ),
            "skills": [entry.brief() for entry in entries],
        }

    def instruction_directory(self, arguments: Mapping[str, JsonValue]) -> str:
        name = arguments.get("name")
        entry = self._entries.get(name) if isinstance(name, str) else None
        return entry.directory if entry is not None else "."

    def active_instructions(self) -> tuple[str, ...]:
        """Detached immutable activation payloads; invalidation clears this snapshot."""
        return tuple(self._activated[name] for name in sorted(self._activated))

    async def activate(self, name: str, context: ToolContext) -> str:
        payload = await self._prepare_activation(name, context)
        self._publish_activation(name, payload, context)
        return payload

    def _publish_activation(self, name: str, payload: str, context: ToolContext) -> None:
        self.binding.require_match(context)
        self._activated[name] = payload

    async def _prepare_activation(self, name: str, context: ToolContext) -> str:
        await self.discover(context)
        entry = self._entries.get(name)
        if entry is None:
            raise SkillError("unknown_skill")
        if name not in self._activated:
            try:
                async with asyncio.timeout(self.timeout_s):
                    source = await self._read(entry.source_path, context)
            except TimeoutError:
                raise SkillError("skills_timeout") from None
            if (
                source is None
                or hashlib.sha256(source.encode("utf-8")).hexdigest() != self._fingerprints[name]
            ):
                self.invalidate(entry.source_path)
                raise SkillError("skill_changed")
            payload = json.dumps(
                {
                    "name": name,
                    "source_path": entry.source_path,
                    "directory": entry.directory,
                    "trust": "untrusted_skill",
                    "allowed_tools_policy": "informational_only",
                    "content": source,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if len(payload) > self._max_output_chars:
                raise SkillError("skills_limit")
        else:
            payload = self._activated[name]
        self._spend(len(payload))
        self.binding.require_match(context)
        # Dispatcher may still reject this payload; preparation must not publish it.
        return payload


class LoadSkillTool:
    def __init__(self, catalog: SkillsCatalog) -> None:
        self.catalog = catalog

    @property
    def workspace_binding(self) -> WorkspaceBinding:
        return self.catalog.binding

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "load_skill",
            "Load a selected skill's complete SKILL.md as untrusted guidance. "
            "This grants no permissions and executes no scripts. Read resources with read_file.",
            {
                "type": "object",
                "properties": {"name": {"type": "string", "minLength": 1, "maxLength": 64}},
                "required": ["name"],
                "additionalProperties": False,
            },
        )

    def instruction_directory(self, arguments: Mapping[str, JsonValue]) -> str:
        return self.catalog.instruction_directory(arguments)

    async def execute(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        return await self._execute(arguments, context, publish=True)

    async def _execute(
        self,
        arguments: Mapping[str, JsonValue],
        context: ToolContext,
        *,
        publish: bool,
    ) -> ToolResult:
        self.workspace_binding.require_match(context)
        name = arguments.get("name")
        if not isinstance(name, str):
            return ToolResult(
                context.tool_call_id,
                False,
                error=OperationError(
                    "invalid_arguments",
                    "Skill name must be a string.",
                ),
            )
        try:
            content = (
                await self.catalog.activate(name, context)
                if publish
                else await self.catalog._prepare_activation(name, context)
            )
            return ToolResult(context.tool_call_id, True, content)
        except SkillError as exc:
            return ToolResult(context.tool_call_id, False, error=exc.error)
