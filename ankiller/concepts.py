"""Important-concept extraction and concept-note body generation.

Concepts are the candidates the user gets prompted about — for each one they
choose: external link / empty note / fill-from-source / AI placeholder /
merge with existing / skip.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urljoin

from anthropic import Anthropic

from .render import strip_code_fences

MAX_CONTENT_CHARS = 60_000


@dataclass
class Concept:
    term: str
    importance: int  # 1-10 (10 = central thesis)
    external_url: Optional[str]
    one_line: str  # short context shown to the user during the prompt


def extract_concepts(
    client: Anthropic,
    model: str,
    content_with_links: str,
    source_url: str,
) -> list[Concept]:
    """Identify important concepts in the page, sorted by importance (desc).

    `content_with_links` should be the page text with markdown-style [text](url)
    links preserved (use `fetch_page_full(...)['text_with_links']`) so the
    model can surface external references for each concept.

    `source_url` is used as a backstop to absolutize any relative URLs the
    model returns. fetch_page_full already absolutizes its input; this is a
    second layer in case of model hallucinations.
    """
    truncated = content_with_links[:MAX_CONTENT_CHARS]
    msg = client.messages.create(
        model=model,
        max_tokens=4096,
        system=(
            "You identify important terms/concepts in articles that would "
            "benefit from their own note in a personal knowledge base. "
            "Respond with JSON only — no prose, no code fences."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    "Identify the most important concepts in the content below. "
                    "For each, provide:\n"
                    '  - "term": canonical, concise name\n'
                    '  - "importance": 1-10 (10 = central; 1 = peripheral)\n'
                    '  - "external_url": URL of an external link in the page that '
                    "defines/references this concept, or null if there isn't one\n"
                    '  - "one_line": brief description for the user\'s context\n\n'
                    "TERM-NAMING RULES (important):\n"
                    "- Keep terms short — typically 1–4 words, max 5\n"
                    '- Use Title Case ("Machine Learning", not "machine learning")\n'
                    "- PRESERVE acronym casing (AI, API, ETL, GPU, ML, NLP, REST, "
                    "SQL, JSON, HTTP, GraphQL, etc.)\n"
                    "- PRESERVE canonical product/library casing (iPhone, "
                    "scikit-learn, PostgreSQL, TensorFlow, etc.)\n"
                    "- Prefer the canonical form, not a verbose phrase "
                    '(e.g. "Bronze Layer", not "bronze layer of raw data")\n\n'
                    "OTHER GUIDELINES:\n"
                    "- Aim for 5–15 concepts (more on long pages)\n"
                    "- Skip generic words ('data', 'system') unless used in a "
                    "specific technical sense\n"
                    "- Skip the page's main subject if a note for it would be redundant\n"
                    "- Sort by importance, most important first\n"
                    "- The text uses [link text](url) markdown for inline links — "
                    "if you find one that defines or references a concept, put "
                    "the URL in external_url. Otherwise external_url is null.\n\n"
                    'Return: {"concepts": [{"term": ..., "importance": ..., '
                    '"external_url": ..., "one_line": ...}, ...]}\n\n'
                    f'CONTENT:\n"""\n{truncated}\n"""'
                ),
            }
        ],
    )
    raw = "".join(b.text for b in msg.content if b.type == "text")
    parsed = json.loads(strip_code_fences(raw))
    concepts = []
    for c in parsed["concepts"]:
        ext = c.get("external_url") or None
        # Defensive backstop — fetch_page_full absolutizes the markdown links
        # it sees, but the model could still emit a relative URL (hallucination,
        # truncation, etc). urljoin is a no-op on absolutes.
        if ext:
            ext = urljoin(source_url, ext)
        concepts.append(
            Concept(
                term=c["term"],
                importance=int(c.get("importance", 5)),
                external_url=ext,
                one_line=c.get("one_line", ""),
            )
        )
    # Defensive sort in case the model didn't sort
    concepts.sort(key=lambda c: c.importance, reverse=True)
    return concepts


def fill_concept_notes(
    client: Anthropic,
    model: str,
    source_content: str,
    source_url: str,
    requests: list[dict],  # see below
) -> dict[str, str]:
    """Generate body content for concept notes in one batched API call.

    Each request dict has:
      term:           str
      mode:           "from_source" | "placeholder" | "merge"
      existing_body:  str (only required for mode="merge")

    Returns {term: markdown_body}. Body excludes the title heading; the
    caller prepends '# Term' when writing the note.
    """
    if not requests:
        return {}

    spec_blocks: list[str] = []
    for req in requests:
        term = req["term"]
        mode = req["mode"]
        if mode == "merge":
            existing = req.get("existing_body", "").strip() or "(empty)"
            spec_blocks.append(
                f'TERM: "{term}"  (mode: merge)\n'
                f"EXISTING NOTE BODY:\n"
                f'"""\n{existing}\n"""'
            )
        else:
            spec_blocks.append(f'TERM: "{term}"  (mode: {mode})')

    msg = client.messages.create(
        model=model,
        max_tokens=8192,
        system=(
            "You are filling in or merging note bodies for an Obsidian "
            "knowledge base. Output valid JSON only — no prose, no code "
            "fences around the output."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    "For each request below, write the note's body content. "
                    "Do NOT include the '# Title' heading; the file is named "
                    "for the concept and the title is added separately by "
                    "the writer.\n\n"
                    "MODES:\n\n"
                    "── from_source (fresh note from THIS page) ──\n"
                    "  - 2-4 paragraphs of well-formatted markdown\n"
                    "  - Include specific facts, definitions, examples found "
                    "in the SOURCE CONTENT\n"
                    "  - Use **bold** for key terms; lists/tables when they help\n"
                    "  - Begin with this exact line:\n"
                    f"    > Extracted from [source]({source_url})\n\n"
                    "── placeholder (AI stub from your general knowledge) ──\n"
                    "  - 1-2 paragraphs from your general knowledge\n"
                    "  - Begin with this Obsidian callout exactly:\n"
                    "    > [!note] AI-generated placeholder\n"
                    "    > This stub was created automatically and may need review.\n"
                    f"    > See [source]({source_url}) for the page that triggered it.\n\n"
                    "── merge (integrate existing note + info from THIS page) ──\n"
                    "  - Preserve all factual content from EXISTING NOTE BODY\n"
                    "  - Add new info from SOURCE CONTENT where it doesn't duplicate\n"
                    "  - Integrate naturally — don't just append a section\n"
                    "  - **REMOVE** the `> [!note] AI-generated placeholder` "
                    "callout if it appears in the existing body, since real "
                    "source content is now being added\n"
                    "  - **REMOVE** any `> Extracted from [source](...)` quote "
                    "from the existing body — source URLs go in frontmatter, "
                    "not the body, when there are multiple sources\n"
                    "  - DO NOT include source URLs in the body — those go in "
                    "frontmatter and will be added by the writer\n"
                    "  - Output the complete merged body, ready to write\n\n"
                    f"REQUESTS:\n\n" + "\n\n".join(spec_blocks) + "\n\n"
                    f'SOURCE CONTENT:\n"""\n{source_content[:MAX_CONTENT_CHARS]}\n"""\n\n'
                    'Return: {"notes": [{"term": "...", "body": "..."}, ...]}'
                ),
            }
        ],
    )
    raw = "".join(b.text for b in msg.content if b.type == "text")
    parsed = json.loads(strip_code_fences(raw))
    return {n["term"]: n["body"] for n in parsed["notes"]}
