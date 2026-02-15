#!/usr/bin/env python3
"""
Minimal single-turn example of Cohere tool use without the agentic loop.

Demonstrates the raw step-by-step workflow:
1. Define tool schemas
2. Send chat request with tools
3. Detect and parse tool calls
4. Execute tools locally
5. Send tool results back
6. Process the final response

Usage:
    python scripts/single_turn.py
    python scripts/single_turn.py --query "What is 42 * 17?"
    python scripts/single_turn.py --help

Environment:
    CO_API_KEY or COHERE_API_KEY must be set.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.factory import create_client
from src.tools.definitions import get_calculator_tool, get_weather_tool
from src.tools.implementations import calculator, get_weather

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Map tool names to their implementations
TOOL_DISPATCH = {
    "calculator": calculator,
    "get_weather": get_weather,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        default="What's the weather in Tokyo and what is 25 * 4?",
        help="The user query to send",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="command-a-03-2025",
        help="Cohere model name",
    )
    args = parser.parse_args()

    # ── Step 1: Define tool schemas ──────────────────────────────────────
    logger.info("Step 1: Defining tool schemas")
    tools = [get_calculator_tool(), get_weather_tool()]
    for t in tools:
        logger.info("  Tool: %s", t.function.name)

    # ── Step 2: Send initial chat request with tools ─────────────────────
    logger.info("Step 2: Sending chat request with tools")
    client = create_client()
    messages = [{"role": "user", "content": args.query}]

    response = client.chat(
        model=args.model,
        messages=messages,
        tools=tools,
        temperature=0.3,
    )

    # ── Step 3: Detect and parse tool calls ──────────────────────────────
    logger.info("Step 3: Checking for tool calls (finish_reason=%s)", response.finish_reason)
    tool_calls = getattr(response.message, "tool_calls", None)

    if not tool_calls:
        print(f"No tools called. Response: {response.message.content}")
        return

    logger.info("  Found %d tool call(s)", len(tool_calls))

    # Build the assistant message for conversation history
    assistant_msg = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in tool_calls
        ],
    }
    if hasattr(response.message, "tool_plan") and response.message.tool_plan:
        assistant_msg["tool_plan"] = response.message.tool_plan

    messages.append(assistant_msg)

    # ── Step 4: Execute tool functions ───────────────────────────────────
    logger.info("Step 4: Executing tool functions locally")
    tool_results = []
    for tc in tool_calls:
        name = tc.function.name if tc.function else "unknown"
        args_str = tc.function.arguments if tc.function else "{}"
        parsed_args = json.loads(args_str) if args_str else {}

        logger.info("  Calling %s(%s)", name, parsed_args)

        if name in TOOL_DISPATCH:
            result = TOOL_DISPATCH[name](**parsed_args)
        else:
            result = json.dumps({"error": f"Unknown tool: {name}"})

        tool_results.append((tc.id, result))
        logger.info("  Result: %s", result)

    # ── Step 5: Send tool results back ───────────────────────────────────
    logger.info("Step 5: Sending tool results back to the model")
    for tool_call_id, result in tool_results:
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": result,
        })

    response = client.chat(
        model=args.model,
        messages=messages,
        tools=tools,
        temperature=0.3,
    )

    # ── Step 6: Process the final response ───────────────────────────────
    logger.info("Step 6: Processing final response (finish_reason=%s)", response.finish_reason)

    # Extract text
    text = ""
    if hasattr(response.message, "content") and response.message.content:
        if isinstance(response.message.content, list):
            text = "".join(
                block.text for block in response.message.content if hasattr(block, "text")
            )
        else:
            text = str(response.message.content)

    print(f"\nQuery: {args.query}")
    print(f"Response: {text}")

    if hasattr(response, "usage") and response.usage:
        print(f"\nUsage: {response.usage}")


if __name__ == "__main__":
    main()
