"""Markdown utilities."""
from __future__ import annotations

import re

import markdown as md_lib

# One reusable Markdown instance. Extensions chosen for what models reliably
# emit: fenced code, tables, sane lists. Cloze markers like {{c1::x}} pass
# through untouched (not markdown syntax).
_md = md_lib.Markdown(
    extensions=["fenced_code", "tables", "sane_lists"],
    output_format="html5",
)


def md_to_html(text: str) -> str:
    """Render markdown text to HTML."""
    if not text:
        return ""
    _md.reset()
    return _md.convert(text)


def strip_code_fences(text: str) -> str:
    """Strip surrounding ```json / ```markdown / ``` fences from a model response."""
    text = text.strip()
    text = re.sub(r"^```(?:json|markdown|md)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()
