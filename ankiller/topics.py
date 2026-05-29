"""Topic extraction — identify distinct topics in a page for the user to choose from."""

from __future__ import annotations

import json

from anthropic import Anthropic

from .render import strip_code_fences

MAX_CONTENT_CHARS = 60_000


def extract_topics(client: Anthropic, model: str, content: str) -> list[dict]:
    """Have Claude identify distinct topics in content for flashcard/note material.

    Returns a list of {"name": str, "summary": str} dicts.
    """
    truncated = content[:MAX_CONTENT_CHARS]
    msg = client.messages.create(
        model=model,
        max_tokens=2048,
        system=(
            "You analyze articles and educational content and surface the "
            "distinct topics that would make good flashcard or note material. "
            "Respond with JSON only — no prose, no code fences."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    "Identify 3–10 distinct topics in the content below. "
                    "For each topic give:\n"
                    '  - "name": 3–6 word label\n'
                    '  - "summary": one sentence describing the topic\n\n'
                    'Return: {"topics": [{"name": "...", "summary": "..."}, ...]}\n\n'
                    f'CONTENT:\n"""\n{truncated}\n"""'
                ),
            }
        ],
    )
    raw = "".join(b.text for b in msg.content if b.type == "text")
    return json.loads(strip_code_fences(raw))["topics"]
