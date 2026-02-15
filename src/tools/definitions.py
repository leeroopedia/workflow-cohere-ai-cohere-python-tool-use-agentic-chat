"""
Tool schema definitions for Cohere V2 tool use.

Each function returns a ``cohere.ToolV2`` object that describes an available
tool to the model.  The JSON Schema in ``parameters`` tells the model what
arguments the function accepts.
"""

from typing import Dict, Any

from cohere import ToolV2


def _make_tool(name: str, description: str, parameters: Dict[str, Any]) -> ToolV2:
    """Helper to create a ToolV2 with the standard 'function' type."""
    return ToolV2(
        type="function",
        function={
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    )


def get_calculator_tool() -> ToolV2:
    """Return a tool definition for a basic arithmetic calculator."""
    return _make_tool(
        name="calculator",
        description=(
            "Evaluates a mathematical expression and returns the numeric result. "
            "Supports addition, subtraction, multiplication, division, and exponentiation."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate, e.g. '2 + 3 * 4'.",
                },
            },
            "required": ["expression"],
        },
    )


def get_weather_tool() -> ToolV2:
    """Return a tool definition for fetching current weather information."""
    return _make_tool(
        name="get_weather",
        description=(
            "Returns the current weather for a given city, including temperature, "
            "conditions, and humidity."
        ),
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name to get weather for, e.g. 'San Francisco'.",
                },
                "units": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature units. Defaults to 'celsius'.",
                },
            },
            "required": ["city"],
        },
    )


def get_web_search_tool() -> ToolV2:
    """Return a tool definition for performing a web search."""
    return _make_tool(
        name="web_search",
        description=(
            "Searches the web for information about a given query and returns "
            "a list of relevant results with titles, snippets, and URLs."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string.",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return. Defaults to 3.",
                },
            },
            "required": ["query"],
        },
    )
