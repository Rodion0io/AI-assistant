"""Native tool registration and dispatch, without concrete external tools."""

from .dispatcher import ToolDispatcher
from .registry import ToolRegistry

__all__ = ["ToolDispatcher", "ToolRegistry"]
