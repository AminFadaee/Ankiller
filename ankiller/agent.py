"""Generic Claude tool-use loop, plus the shared read_excerpt tool definition."""
from __future__ import annotations

from typing import Any, Callable, Optional

from anthropic import Anthropic


READ_EXCERPT_TOOL = {
    "name": "read_excerpt",
    "description": (
        "Re-read a slice of the source content by character offset. Use this "
        "to double-check a fact before committing, especially for numbers, "
        "dates, names, and direct claims."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "start": {
                "type": "integer",
                "description": "Start character offset (0-indexed, inclusive).",
            },
            "end": {
                "type": "integer",
                "description": "End character offset (exclusive).",
            },
        },
        "required": ["start", "end"],
    },
}


class Done:
    """Sentinel a handler returns to terminate the agent loop with a value."""

    __slots__ = ("value", "ack")

    def __init__(self, value: Any, ack: str = "Saved."):
        self.value = value
        self.ack = ack  # what to send back as the tool_result content


def make_read_excerpt_handler(
    content: str,
    on_call: Optional[Callable[[int, int, int], None]] = None,
) -> Callable[[dict], str]:
    """Build a handler for read_excerpt that returns the requested slice.

    `on_call(start, end, length)` is invoked for each call, useful for printing
    a trace line.
    """
    def handler(tu_input: dict) -> str:
        start = max(0, int(tu_input.get("start", 0)))
        end = min(len(content), int(tu_input.get("end", start + 500)))
        excerpt = content[start:end]
        if on_call:
            on_call(start, end, len(excerpt))
        return excerpt or "(empty)"
    return handler


def run_agent_loop(
    client: Anthropic,
    model: str,
    system: str,
    user_message: str,
    tools: list[dict],
    handlers: dict[str, Callable[[dict], Any]],
    on_text: Optional[Callable[[str], None]] = None,
    max_turns: int = 12,
    max_tokens: int = 8192,
) -> Any:
    """Run a tool-use loop. Returns the value from whichever handler returned a Done.

    Each handler takes the tool's `input` dict and returns either:
      - a string: continue, send the string back as tool_result content
      - a Done(value): terminate the loop, return `value` to the caller

    Raises RuntimeError if max_turns is hit without a terminating Done.
    """
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]

    for _turn in range(max_turns):
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            messages=messages,
        )

        if on_text:
            text = "".join(b.text for b in response.content if b.type == "text").strip()
            if text:
                on_text(text)

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            break

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        terminal_value: Any = None
        terminated = False
        for tu in tool_uses:
            handler = handlers.get(tu.name)
            if handler is None:
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": f"Unknown tool: {tu.name}",
                    "is_error": True,
                })
                continue
            result = handler(tu.input)
            if isinstance(result, Done):
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": result.ack,
                })
                terminal_value = result.value
                terminated = True
            else:
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": str(result),
                })

        messages.append({"role": "user", "content": tool_results})
        if terminated:
            return terminal_value

    raise RuntimeError(
        f"Agent loop ended after {max_turns} turns without a terminating Done."
    )
