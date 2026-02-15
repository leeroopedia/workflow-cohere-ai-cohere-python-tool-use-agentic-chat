# Cohere Tool-Use Agentic Chat

> Build AI agents that call external tools and incorporate real-world data into their responses, powered by Cohere's function-calling API.

## Overview

### What is this?

This project implements the **tool use** (function calling) pattern with Cohere language models. The model decides which tools to invoke based on a user's question, generates structured arguments, executes the tools locally, and weaves the results into a coherent final answer. It supports multi-turn agentic loops where the model can call tools repeatedly until it has enough information to respond.

### Why use this?

Without tool use, language models can only draw on their training data. They cannot look up live information, perform calculations, or interact with external systems. This workflow bridges that gap — giving the model access to functions you define (APIs, databases, calculators, search engines) so it can produce grounded, accurate, up-to-date answers.

### When to use this?

Use this workflow when you need the model to:

- Fetch real-time data (weather, stock prices, database records)
- Perform precise computations (math, unit conversions)
- Interact with external services (CRM lookups, ticket creation, inventory checks)
- Chain multiple operations together in a single conversation turn

**Example use cases:**
- A customer-support bot that checks order status and processes returns
- A research assistant that searches the web and summarizes findings
- An analytics copilot that queries databases and computes metrics

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Cohere API key](https://dashboard.cohere.com/api-keys)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-cohere-ai-cohere-python-tool-use-agentic-chat.git
cd workflow-cohere-ai-cohere-python-tool-use-agentic-chat
pip install -r requirements.txt
```

### Set your API key

```bash
export CO_API_KEY="your-cohere-api-key"
```

### Run the interactive agent

```bash
python scripts/run_agent.py
```

### Run a single query

```bash
python scripts/run_agent.py -m "What is 42 * 17 and what's the weather in Paris?"
```

---

## Project Structure

```
workflow-cohere-ai-cohere-python-tool-use-agentic-chat/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Model, temperature, tool selection
├── src/
│   ├── agent/
│   │   ├── __init__.py
│   │   └── loop.py             # Core agentic loop (detect → execute → respond)
│   ├── client/
│   │   ├── __init__.py
│   │   └── factory.py          # Cohere ClientV2 creation and config
│   └── tools/
│       ├── __init__.py
│       ├── definitions.py      # ToolV2 JSON Schema declarations
│       ├── implementations.py  # Python functions behind each tool
│       └── registry.py         # Maps tool names to schemas + callables
├── scripts/
│   ├── run_agent.py            # Interactive REPL & single-query CLI
│   └── single_turn.py          # Minimal step-by-step example
└── examples/
    └── custom_tools.py         # How to add your own tools
```

**Why this structure?** The project separates tool *definitions* (JSON Schemas the model sees) from tool *implementations* (Python functions that run locally) and from the *agentic loop* (orchestration logic). This makes it straightforward to add new tools without touching the loop, or to swap the orchestration strategy without rewriting tools.

---

## Configuration

Edit `config/default.yaml` or pass CLI flags to override settings.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Cohere model identifier | `command-a-03-2025` |
| `temperature` | Sampling randomness (0.0–1.0) | `0.3` |
| `max_iterations` | Max agentic loop cycles before halting | `10` |
| `strict_tools` | Enforce exact JSON Schema compliance on tool arguments | `false` |
| `system_message` | System prompt prepended to conversations | *(see config file)* |
| `enabled_tools` | Which built-in tools to activate | `[calculator, get_weather, web_search]` |

### CLI Flags

```
--model MODEL          Override the model name
--api-key KEY          Override the API key
--max-iterations N     Override max loop iterations
--temperature T        Override sampling temperature
--strict-tools         Enable strict tool argument validation
--message, -m MSG      Run a single query instead of the REPL
--verbose, -v          Enable debug logging
--config PATH          Path to YAML config file
```

---

## Detailed Usage

### Step-by-Step Workflow

The tool-use pattern follows six steps, matching the [Cohere tool use guide](https://docs.cohere.com/docs/tools):

1. **Define tool schemas** — Declare `ToolV2` objects with JSON Schema parameters so the model knows what functions are available.
2. **Send chat request with tools** — Call `client.chat()` with the user message and tool list.
3. **Detect tool calls** — Check if `response.message.tool_calls` is non-empty and `finish_reason` is `TOOL_CALL`.
4. **Execute tools locally** — Parse the JSON arguments and call your Python function.
5. **Send results back** — Append tool result messages (role `"tool"`) to the conversation and call `client.chat()` again.
6. **Process the final response** — When the model responds without tool calls, extract the text answer.

The `AgenticLoop` class in `src/agent/loop.py` automates steps 2–6 in a loop.

### Adding Custom Tools

```python
from cohere import ToolV2
from src.tools.registry import ToolRegistry
from src.agent.loop import AgenticLoop
from src.client.factory import create_client

# 1. Define the schema
my_tool = ToolV2(
    type="function",
    function={
        "name": "lookup_user",
        "description": "Look up a user by email address.",
        "parameters": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "User email"}
            },
            "required": ["email"],
        },
    },
)

# 2. Implement the function
def lookup_user(email: str) -> str:
    return '{"name": "Alice", "email": "alice@example.com", "plan": "pro"}'

# 3. Register and run
registry = ToolRegistry()
registry.register(my_tool, lookup_user)

agent = AgenticLoop(client=create_client(), registry=registry)
result = agent.run("What plan is alice@example.com on?")
print(result.text)
```

See `examples/custom_tools.py` for a complete runnable example.

### Minimal Single-Turn Example

For understanding the raw mechanics without the loop abstraction:

```bash
python scripts/single_turn.py --query "What is the square root of 144?"
```

This script walks through each step with logging so you can see exactly what messages are sent and received.

---

## References

- [Cohere Python SDK](https://github.com/cohere-ai/cohere-python) — the underlying client library
- [Cohere Tool Use Guide](https://docs.cohere.com/docs/tools) — official documentation on function calling
- [Cohere Structured Outputs Guide](https://docs.cohere.com/docs/structured-outputs-json) — strict tool mode details
- [Cohere API Reference](https://docs.cohere.com/reference/chat) — V2 chat endpoint specification

---

## License

MIT
