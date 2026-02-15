"""
Concrete implementations for the built-in example tools.

These are intentionally simple (and some are mock) so the workflow can be
demonstrated without external service dependencies.  Replace them with real
implementations (API calls, database queries, etc.) for production use.
"""

from __future__ import annotations

import json
import math
import re
from typing import Optional


def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely.

    Supports basic arithmetic operators and common math functions.

    Args:
        expression: A mathematical expression string, e.g. ``"2 + 3 * 4"``.

    Returns:
        JSON string with the expression and its numeric result.
    """
    allowed_names = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pow": pow,
        "sqrt": math.sqrt,
        "pi": math.pi,
        "e": math.e,
    }

    # Only allow digits, operators, parentheses, dots, and whitelisted names
    sanitized = expression.strip()
    if not re.match(r"^[\d\s+\-*/().,%a-z]+$", sanitized, re.IGNORECASE):
        return json.dumps({"error": f"Invalid expression: {expression}"})

    try:
        result = eval(sanitized, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return json.dumps({"expression": expression, "result": float(result)})
    except Exception as exc:
        return json.dumps({"error": f"Could not evaluate '{expression}': {exc}"})


def get_weather(city: str, units: Optional[str] = "celsius") -> str:
    """Return mock weather data for a city.

    In a real application this would call a weather API (e.g. OpenWeatherMap).

    Args:
        city: The city name.
        units: ``"celsius"`` or ``"fahrenheit"``. Defaults to ``"celsius"``.

    Returns:
        JSON string with temperature, conditions, and humidity.
    """
    # Deterministic mock data keyed on the first character of the city name
    seed = ord(city[0].lower()) if city else 65
    temp_c = 10 + (seed % 25)
    humidity = 30 + (seed % 50)
    conditions = ["sunny", "cloudy", "partly cloudy", "rainy", "windy"][seed % 5]

    if units == "fahrenheit":
        temp = round(temp_c * 9 / 5 + 32, 1)
        unit_label = "F"
    else:
        temp = temp_c
        unit_label = "C"

    return json.dumps({
        "city": city,
        "temperature": temp,
        "units": unit_label,
        "conditions": conditions,
        "humidity_percent": humidity,
    })


def web_search(query: str, num_results: Optional[int] = 3) -> str:
    """Return mock web search results.

    In a real application this would call a search API (e.g. Tavily, SerpAPI).

    Args:
        query: The search query.
        num_results: Maximum number of results. Defaults to 3.

    Returns:
        JSON string with a list of search result objects.
    """
    results = []
    for i in range(min(num_results or 3, 5)):
        results.append({
            "title": f"Result {i + 1} for '{query}'",
            "snippet": f"This is a mock search result snippet about {query}.",
            "url": f"https://example.com/result{i + 1}",
        })

    return json.dumps({"query": query, "results": results})
