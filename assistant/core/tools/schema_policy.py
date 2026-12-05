"""Bounded JSON / regex profile around jsonschema, not a second schema validator.

These are practical admission/work limits, not preemptive CPU deadlines. Keep
semantic validation in jsonschema; reject unsupported input rather than simplify.
"""

import math
import re
from collections.abc import Mapping

MAX_ARGUMENT_CHARS = 1_048_576
MAX_SCHEMA_CHARS = 64_000
MAX_SCHEMA_EXPANSION = 1024
MAX_VALIDATION_WORK = 5_000_000


class ValidationLimit(ValueError):
    """Safe admission/work-budget rejection."""


def json_weights(value: object, *, schema: bool = False) -> dict[int, int]:
    """Bound before copying/serializing/validating; return per-value work weights."""
    maximum = MAX_SCHEMA_CHARS if schema else 262_144
    pending: list[tuple[object, int, bool]] = [(value, 0, False)]
    weights: dict[int, int] = {}
    nodes = 0
    units = 0
    active: set[int] = set()
    while pending:
        item, depth, leaving = pending.pop()
        if leaving:
            active.remove(id(item))
            assert isinstance(item, Mapping | list | tuple)
            children = list(item.values()) if isinstance(item, Mapping) else list(item)
            weights[id(item)] = 1 + sum(weights[id(child)] for child in children)
            if isinstance(item, Mapping):
                weights[id(item)] += sum(len(key) for key in item)
            continue
        nodes += 1
        if nodes > (2048 if schema else 4096) or depth > (16 if schema else 32):
            raise ValidationLimit("JSON structure exceeds the profile")
        if isinstance(item, Mapping | list | tuple):
            if len(item) > 256 or id(item) in active:
                raise ValidationLimit("JSON container exceeds the profile")
            active.add(id(item))
            pending.append((item, depth, True))
            if isinstance(item, Mapping):
                for key, child in item.items():
                    if not isinstance(key, str) or len(key) > 4096:
                        raise ValidationLimit("JSON keys exceed the profile")
                    units += len(key)
                    pending.append((child, depth + 1, False))
            else:
                pending.extend((child, depth + 1, False) for child in item)
            units += 1
        elif isinstance(item, str):
            if len(item) > (MAX_SCHEMA_CHARS if schema else 131_072):
                raise ValidationLimit("JSON string exceeds the profile")
            weights[id(item)] = max(1, len(item))
            units += len(item)
        elif item is None or isinstance(item, bool | int | float):
            if isinstance(item, int) and item.bit_length() > 425:
                raise ValidationLimit("JSON integer exceeds the profile")
            if isinstance(item, float) and not math.isfinite(item):
                raise ValidationLimit("JSON numbers must be finite")
            weights[id(item)] = 1
            units += 1
        else:
            raise ValidationLimit("Expected finite JSON data")
        if units > maximum:
            raise ValidationLimit("JSON data exceeds the profile")
    return weights


def check_json_text(text: str) -> None:
    """Cheap raw size/depth admission before json.loads; strings remain opaque."""
    if len(text) > MAX_ARGUMENT_CHARS:
        raise ValidationLimit("Arguments exceed the raw size limit")
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > 32:
                raise ValidationLimit("Arguments exceed the nesting limit")
        elif char in "]}":
            depth -= 1


def parse_integer(text: str) -> int:
    if len(text.lstrip("-")) > 128:
        raise ValidationLimit("Integer exceeds the digit limit")
    return int(text)


def parse_number(text: str) -> float:
    if len(text) > 128:
        raise ValidationLimit("Number exceeds the digit limit")
    number = float(text)
    if not math.isfinite(number):
        raise ValidationLimit("Number must be finite")
    return number


def safe_pattern(pattern: str) -> None:
    """Flat regex only: no groups/alternation/backrefs, at most one anchored repeat.

    This is an admission lexer, not a regex engine. re/jsonschema keep semantics.
    """
    if len(pattern) > 256:
        raise ValidationLimit("Regex exceeds the length limit")
    index = 1 if pattern.startswith("^") else 0
    repeats = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "$" and index == len(pattern) - 1:
            break
        if char == "\\":
            index += 1
            if index >= len(pattern) or pattern[index] not in r"dDsSwW.\-+*?{}[]()|^$\\":
                raise ValidationLimit("Unsupported regex escape")
            index += 1
        elif char == "[":
            index += 1
            while index < len(pattern) and pattern[index] != "]":
                if pattern[index] == "\\":
                    index += 1
                    if index >= len(pattern) or pattern[index] not in r"dDsSwW\-[]^\\":
                        raise ValidationLimit("Unsupported character class")
                elif pattern[index] == "[":
                    raise ValidationLimit("Nested character classes are unsupported")
                index += 1
            if index == len(pattern):
                raise ValidationLimit("Unclosed character class")
            index += 1
        elif char in "^$()|*+?{}]":
            raise ValidationLimit("Unsupported regex construct")
        else:
            index += 1
        if index < len(pattern) and pattern[index] in "*+?{":
            repeats += 1
            if repeats > 1 or not pattern.startswith("^"):
                raise ValidationLimit("Only one anchored regex repeat is supported")
            if pattern[index] == "{":
                end = pattern.find("}", index)
                if end < 0:
                    raise ValidationLimit("Unclosed regex repeat")
                parts = pattern[index + 1 : end].split(",")
                if (
                    len(parts) > 2
                    or not all(p.isascii() and p.isdigit() for p in parts)
                    or any(len(p) > 4 or int(p) > 4096 for p in parts)
                ):
                    raise ValidationLimit("Regex repeat exceeds the profile")
                index = end + 1
            else:
                index += 1
    try:
        re.compile(pattern)
    except re.error:
        raise ValidationLimit("Invalid regex") from None
