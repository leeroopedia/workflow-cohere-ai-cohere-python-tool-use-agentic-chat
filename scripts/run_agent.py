#!/usr/bin/env python3
"""
Run the Cohere tool-use agentic chat in an interactive REPL.

Usage:
    python scripts/run_agent.py
    python scripts/run_agent.py --model command-a-03-2025
    python scripts/run_agent.py --config config/default.yaml
    python scripts/run_agent.py --help

Environment:
    CO_API_KEY or COHERE_API_KEY must be set.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from project root without installing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.factory import create_client
from src.agent.loop import AgenticLoop
from src.tools.registry import ToolRegistry
from src.tools.definitions import get_calculator_tool, get_weather_tool, get_web_search_tool
from src.tools.implementations import calculator, get_weather, web_search

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

TOOL_MAP = {
    "calculator": (get_calculator_tool, calculator),
    "get_weather": (get_weather_tool, get_weather),
    "web_search": (get_web_search_tool, web_search),
}


def load_config(path: str | None) -> dict:
    """Load a YAML config file, returning an empty dict if not found."""
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        logger.warning("Config file '%s' not found, using defaults", path)
        return {}
    try:
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        logger.warning("PyYAML not installed; ignoring config file. Install with: pip install pyyaml")
        return {}


def build_registry(enabled_tools: list[str] | None = None) -> ToolRegistry:
    """Build a ToolRegistry with the specified (or all) built-in tools."""
    registry = ToolRegistry()
    tools_to_register = enabled_tools or list(TOOL_MAP.keys())

    for name in tools_to_register:
        if name not in TOOL_MAP:
            logger.warning("Unknown tool '%s', skipping", name)
            continue
        schema_fn, impl_fn = TOOL_MAP[name]
        registry.register(schema_fn(), impl_fn)
        logger.info("Registered tool: %s", name)

    return registry


def run_interactive(agent: AgenticLoop, system_message: str | None) -> None:
    """Run an interactive REPL loop."""
    print("\nCohere Tool-Use Agentic Chat")
    print("=" * 40)
    print("Type your message and press Enter.")
    print("Type 'quit' or 'exit' to stop.\n")

    history: list = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        result = agent.run(
            user_message=user_input,
            system_message=system_message,
            history=history,
        )

        print(f"\nAssistant: {result.text}")

        if result.tool_calls_made:
            print(f"  [Tools used: {', '.join(tc['name'] for tc in result.tool_calls_made)}]")

        print(f"  [Iterations: {result.iterations} | Finish: {result.finish_reason}]")
        print()

        # Maintain conversation history
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result.text})


def run_single(agent: AgenticLoop, system_message: str | None, message: str) -> None:
    """Run a single query and print the result."""
    result = agent.run(
        user_message=message,
        system_message=system_message,
    )

    print(f"Assistant: {result.text}")
    if result.tool_calls_made:
        print(f"\nTool calls made:")
        for tc in result.tool_calls_made:
            print(f"  - {tc['name']}({tc['arguments']})")
    print(f"\nIterations: {result.iterations}")
    print(f"Finish reason: {result.finish_reason}")
    if result.usage:
        print(f"Usage: {json.dumps(result.usage, indent=2)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Cohere model name (overrides config file)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Cohere API key (overrides CO_API_KEY env var)",
    )
    parser.add_argument(
        "--message", "-m",
        type=str,
        default=None,
        help="Single message to send (non-interactive mode)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Max agentic loop iterations (overrides config file)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (overrides config file)",
    )
    parser.add_argument(
        "--strict-tools",
        action="store_true",
        default=None,
        help="Enforce strict JSON Schema compliance on tool arguments",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load config and apply CLI overrides
    config = load_config(args.config)

    model = args.model or config.get("model", "command-a-03-2025")
    max_iterations = args.max_iterations or config.get("max_iterations", 10)
    temperature = args.temperature if args.temperature is not None else config.get("temperature", 0.3)
    strict_tools = args.strict_tools if args.strict_tools is not None else config.get("strict_tools", False)
    system_message = config.get("system_message")
    enabled_tools = config.get("enabled_tools")

    # Create client and registry
    client = create_client(api_key=args.api_key)
    registry = build_registry(enabled_tools)

    # Create the agentic loop
    agent = AgenticLoop(
        client=client,
        registry=registry,
        model=model,
        max_iterations=max_iterations,
        temperature=temperature,
        strict_tools=strict_tools,
    )

    logger.info("Agent ready (model=%s, tools=%d)", model, len(registry.get_schemas()))

    if args.message:
        run_single(agent, system_message, args.message)
    else:
        run_interactive(agent, system_message)


if __name__ == "__main__":
    main()
