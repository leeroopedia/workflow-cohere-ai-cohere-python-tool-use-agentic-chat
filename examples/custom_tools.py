#!/usr/bin/env python3
"""
Example: Registering custom tools with the agentic loop.

Demonstrates how to define your own tool schemas and implementations,
then plug them into the AgenticLoop for an end-to-end conversation.

Usage:
    python examples/custom_tools.py

Environment:
    CO_API_KEY or COHERE_API_KEY must be set.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cohere import ToolV2

from src.client.factory import create_client
from src.agent.loop import AgenticLoop
from src.tools.registry import ToolRegistry


# ── Define a custom tool schema ──────────────────────────────────────────────

lookup_tool = ToolV2(
    type="function",
    function={
        "name": "lookup_inventory",
        "description": "Look up the current inventory count for a product by its SKU.",
        "parameters": {
            "type": "object",
            "properties": {
                "sku": {
                    "type": "string",
                    "description": "The product SKU identifier, e.g. 'WIDGET-001'.",
                },
            },
            "required": ["sku"],
        },
    },
)


# ── Implement the tool ───────────────────────────────────────────────────────

MOCK_INVENTORY = {
    "WIDGET-001": 142,
    "WIDGET-002": 0,
    "GADGET-100": 37,
}


def lookup_inventory(sku: str) -> str:
    """Look up inventory for a SKU (mock implementation)."""
    count = MOCK_INVENTORY.get(sku.upper())
    if count is None:
        return json.dumps({"error": f"SKU '{sku}' not found"})
    return json.dumps({"sku": sku, "quantity_in_stock": count})


# ── Wire it up ───────────────────────────────────────────────────────────────

def main() -> None:
    registry = ToolRegistry()
    registry.register(lookup_tool, lookup_inventory)

    client = create_client()
    agent = AgenticLoop(
        client=client,
        registry=registry,
        model="command-a-03-2025",
    )

    result = agent.run(
        user_message="How many WIDGET-001 and GADGET-100 do we have in stock?",
        system_message="You are an inventory assistant. Use the lookup tool to check stock levels.",
    )

    print(f"Response: {result.text}")
    print(f"Tool calls: {len(result.tool_calls_made)}")
    for tc in result.tool_calls_made:
        print(f"  - {tc['name']}({tc['arguments']})")


if __name__ == "__main__":
    main()
