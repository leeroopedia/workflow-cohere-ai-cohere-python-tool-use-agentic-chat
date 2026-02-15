"""
Tool registry for mapping tool names to their implementations.

The registry stores ``ToolV2`` schemas alongside Python callables so the
agentic loop can (1) pass schemas to the model and (2) dispatch tool calls
to the correct function at runtime.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from cohere import ToolV2

logger = logging.getLogger(__name__)

ToolFunction = Callable[..., str]


class ToolRegistry:
    """Maintains a mapping of tool name -> (ToolV2 schema, implementation)."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolV2] = {}
        self._implementations: Dict[str, ToolFunction] = {}

    def register(self, tool: ToolV2, implementation: ToolFunction) -> None:
        """Register a tool schema together with its Python implementation.

        Args:
            tool: The Cohere ToolV2 schema describing the function.
            implementation: A callable that accepts keyword arguments matching
                the tool's parameter schema and returns a string result.
        """
        name = tool.function.name
        if name in self._tools:
            logger.warning("Overwriting existing tool registration for '%s'", name)
        self._tools[name] = tool
        self._implementations[name] = implementation
        logger.debug("Registered tool '%s'", name)

    def get_schemas(self) -> List[ToolV2]:
        """Return all registered tool schemas for passing to the chat API."""
        return list(self._tools.values())

    def execute(self, name: str, arguments: str) -> str:
        """Execute a registered tool by name with JSON-encoded arguments.

        Args:
            name: The tool function name (must match a registered tool).
            arguments: A JSON string of keyword arguments for the function.

        Returns:
            The string result from the tool execution.

        Raises:
            KeyError: If no tool with the given name is registered.
            json.JSONDecodeError: If arguments is not valid JSON.
        """
        if name not in self._implementations:
            raise KeyError(f"No tool registered with name '{name}'")

        parsed_args: Dict[str, Any] = json.loads(arguments) if arguments else {}
        logger.info("Executing tool '%s' with args: %s", name, parsed_args)

        try:
            result = self._implementations[name](**parsed_args)
        except Exception as exc:
            error_msg = f"Tool '{name}' failed: {exc}"
            logger.error(error_msg)
            return json.dumps({"error": error_msg})

        return result if isinstance(result, str) else json.dumps(result)

    def has_tool(self, name: str) -> bool:
        """Check whether a tool with the given name is registered."""
        return name in self._implementations
