"""
Core agentic loop that drives multi-turn tool use conversations.

The loop follows these steps each iteration:
1. Send the current message history (with tool schemas) to the Cohere chat API.
2. Check the response for tool calls.
3. If tool calls are present, execute each tool and append results to the
   conversation history, then repeat from step 1.
4. If no tool calls are present, return the final assistant response.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cohere

from src.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class LoopResult:
    """Container for the outcome of an agentic loop run."""

    text: str
    """The final assistant response text."""

    iterations: int
    """Number of chat API calls made."""

    tool_calls_made: List[Dict[str, Any]] = field(default_factory=list)
    """Log of every tool call executed during the loop."""

    finish_reason: Optional[str] = None
    """The finish_reason from the final API response."""

    usage: Optional[Dict[str, Any]] = None
    """Token usage from the final API response."""


class AgenticLoop:
    """Drives a multi-turn tool use conversation with Cohere models.

    Args:
        client: A configured ``cohere.ClientV2`` instance.
        registry: A ``ToolRegistry`` containing available tools.
        model: The Cohere model name to use.
        max_iterations: Safety limit on the number of loop iterations.
        temperature: Sampling temperature for the model.
        strict_tools: Whether to enforce strict JSON Schema compliance on
            tool call arguments.
    """

    def __init__(
        self,
        client: cohere.ClientV2,
        registry: ToolRegistry,
        model: str = "command-a-03-2025",
        max_iterations: int = 10,
        temperature: float = 0.3,
        strict_tools: bool = False,
    ) -> None:
        self.client = client
        self.registry = registry
        self.model = model
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.strict_tools = strict_tools

    def run(
        self,
        user_message: str,
        system_message: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> LoopResult:
        """Execute the agentic loop for a user query.

        Args:
            user_message: The user's input message.
            system_message: Optional system prompt to prepend.
            history: Optional prior conversation history (list of message dicts).

        Returns:
            A ``LoopResult`` containing the final text and execution metadata.
        """
        messages: List[Dict[str, Any]] = []

        if system_message:
            messages.append({"role": "system", "content": system_message})

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": user_message})

        tools = self.registry.get_schemas()
        all_tool_calls: List[Dict[str, Any]] = []

        for iteration in range(1, self.max_iterations + 1):
            logger.info("Agentic loop iteration %d/%d", iteration, self.max_iterations)

            response = self.client.chat(
                model=self.model,
                messages=messages,
                tools=tools if tools else None,
                strict_tools=self.strict_tools if tools else None,
                temperature=self.temperature,
            )

            # Check for tool calls in the response
            tool_calls = getattr(response.message, "tool_calls", None)

            if not tool_calls:
                # No tool calls — the model produced its final answer
                text = self._extract_text(response)
                usage = self._extract_usage(response)
                logger.info(
                    "Loop completed after %d iteration(s). Finish reason: %s",
                    iteration,
                    response.finish_reason,
                )
                return LoopResult(
                    text=text,
                    iterations=iteration,
                    tool_calls_made=all_tool_calls,
                    finish_reason=str(response.finish_reason),
                    usage=usage,
                )

            # Append the assistant message (with tool_calls) to the history
            assistant_msg = self._build_assistant_message(response)
            messages.append(assistant_msg)

            # Execute each tool call and collect results
            for tc in tool_calls:
                func_name = tc.function.name if tc.function else "unknown"
                func_args = tc.function.arguments if tc.function else "{}"
                tool_call_id = tc.id

                logger.info("Tool call: %s(%s)", func_name, func_args)
                all_tool_calls.append({
                    "iteration": iteration,
                    "name": func_name,
                    "arguments": func_args,
                    "tool_call_id": tool_call_id,
                })

                if self.registry.has_tool(func_name):
                    result = self.registry.execute(func_name, func_args or "{}")
                else:
                    result = json.dumps({"error": f"Unknown tool: {func_name}"})
                    logger.warning("Tool '%s' not found in registry", func_name)

                # Append the tool result message
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": result,
                })

        # Max iterations reached
        logger.warning("Max iterations (%d) reached without final response", self.max_iterations)
        return LoopResult(
            text="[Max iterations reached. The model continued requesting tools beyond the safety limit.]",
            iterations=self.max_iterations,
            tool_calls_made=all_tool_calls,
            finish_reason="MAX_ITERATIONS",
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Extract text content from an assistant response."""
        if hasattr(response.message, "content") and response.message.content:
            if isinstance(response.message.content, list):
                parts = []
                for block in response.message.content:
                    if hasattr(block, "text"):
                        parts.append(block.text)
                return "".join(parts)
            return str(response.message.content)
        return ""

    @staticmethod
    def _extract_usage(response: Any) -> Optional[Dict[str, Any]]:
        """Extract usage/token info from the response."""
        if hasattr(response, "usage") and response.usage:
            usage = response.usage
            result: Dict[str, Any] = {}
            if hasattr(usage, "billed_units") and usage.billed_units:
                bu = usage.billed_units
                result["billed_units"] = {
                    "input_tokens": getattr(bu, "input_tokens", None),
                    "output_tokens": getattr(bu, "output_tokens", None),
                }
            if hasattr(usage, "tokens") and usage.tokens:
                tk = usage.tokens
                result["tokens"] = {
                    "input_tokens": getattr(tk, "input_tokens", None),
                    "output_tokens": getattr(tk, "output_tokens", None),
                }
            return result if result else None
        return None

    @staticmethod
    def _build_assistant_message(response: Any) -> Dict[str, Any]:
        """Build a message dict from the assistant's response for the history."""
        msg: Dict[str, Any] = {"role": "assistant"}

        tool_calls = response.message.tool_calls
        if tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name if tc.function else None,
                        "arguments": tc.function.arguments if tc.function else None,
                    },
                }
                for tc in tool_calls
            ]

        if hasattr(response.message, "tool_plan") and response.message.tool_plan:
            msg["tool_plan"] = response.message.tool_plan

        return msg
