"""Obsidian-specific helpers — safe filenames, smart titles, note I/O, merge support."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

# ─── filename + title helpers ──────────────────────────────────────────────

# Characters illegal on Windows filesystems (and risky elsewhere). Obsidian
# also handles slashes specially (folder paths), so we strip those too.
_ILLEGAL_FS = re.compile(r'[/\\:*?"<>|]+')


def safe_filename(term: str) -> str:
    """Sanitize a term for use as both a filename stem AND a wikilink target.

    Both must agree — if the file is `AI-ML.md` the link `[[AI/ML]]` won't
    resolve, so we apply the same transformation to whichever string we use
    for the wikilink.
    """
    cleaned = _ILLEGAL_FS.sub("-", term).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Strip trailing dots/spaces (Windows hates them) and leading dashes
    cleaned = cleaned.strip(". -")
    return cleaned or "Untitled"


# Lowercase these in the middle of a title (English convention).
_TITLE_SMALL_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "but",
        "by",
        "for",
        "from",
        "if",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "via",
        "vs",
        "with",
    }
)


def smart_title(text: str) -> str:
    """Polish a term for display: capitalize lowercase words, leave others alone.

    Unlike `str.title()`:
      - "AI ethics"          → "AI Ethics"          (acronym preserved)
      - "iPhone applications" → "iPhone Applications" (internal cap preserved)
      - "the rise of LLMs"    → "The Rise of LLMs"   (small word lowered, LLMs kept)
      - "machine learning"    → "Machine Learning"
      - "  spaced  out  "     → "Spaced Out"

    Any word that already contains an uppercase letter is left alone — the
    model is asked to provide canonical casing for acronyms and product
    names, and we trust it. Pure-lowercase words get their first letter
    uppercased; small words (the, of, a, …) stay lowercase when they sit
    between other words.
    """
    if not text:
        return text
    words = text.strip().split()
    if not words:
        return ""
    out: list[str] = []
    for i, w in enumerate(words):
        # Has any uppercase already? Trust the model's casing.
        if any(c.isupper() for c in w):
            out.append(w)
            continue
        # All lowercase. Small word in the middle stays lowercase.
        if 0 < i < len(words) - 1 and w in _TITLE_SMALL_WORDS:
            out.append(w)
            continue
        # Standard: capitalize first character.
        out.append(w[0].upper() + w[1:] if w else w)
    return " ".join(out)


# ─── frontmatter handling ───────────────────────────────────────────────────

# Match URLs in frontmatter. The character class deliberately excludes
# things YAML uses for delimiters (quotes, brackets, whitespace).
_URL_IN_FM_RE = re.compile(r'https?://[^\s"\'`\]]+')


def _split_frontmatter(text: str) -> tuple[str, str]:
    """Return (frontmatter_text, body_text). Empty frontmatter if none found."""
    # Normalize CRLF for the search
    if not text.startswith("---"):
        return "", text
    rest = text[3:]
    if rest.startswith("\r\n"):
        rest = rest[2:]
        opened_with = "\r\n"
    elif rest.startswith("\n"):
        rest = rest[1:]
        opened_with = "\n"
    else:
        return "", text
    m = re.search(r"\r?\n---\s*(?:\r?\n|\Z)", rest)
    if not m:
        return "", text
    return rest[: m.start()], rest[m.end() :]


# ─── ExistingNote: read + analyze a vault file before merging ──────────────


@dataclass
class ExistingNote:
    path: Path
    raw: str
    body: str  # everything after the closing --- (or full text if no FM)
    frontmatter_text: str  # raw FM body (between --- markers)
    sources: list[str]  # URLs found in frontmatter, deduped, in source order

    @property
    def is_ai_placeholder(self) -> bool:
        # Match the callout we generate for AI placeholders. Look only in the
        # head of the body to avoid false positives from notes that mention
        # placeholders in other contexts.
        return "AI-generated placeholder" in self.body[:500]

    @property
    def is_empty(self) -> bool:
        """True when the body is just a title heading (or near-empty)."""
        # Strip the leading "# Title" line, then check what's left. 15 chars
        # is roughly "shorter than a single sentence" — enough to call it a stub.
        stripped = re.sub(r"^\s*#\s+.*?(?:\n|$)", "", self.body, count=1).strip()
        return len(stripped) < 15


def parse_existing_note(path: Path) -> ExistingNote:
    """Read and parse a vault note. URLs in frontmatter are extracted as a list."""
    raw = path.read_text(encoding="utf-8")
    fm_text, body = _split_frontmatter(raw)

    # Just regex URLs out of the FM. We don't need a full YAML parser to
    # support both `source: url` (legacy) and `sources: [url1, url2]` (new).
    urls = _URL_IN_FM_RE.findall(fm_text)
    seen: set[str] = set()
    deduped: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            deduped.append(u)

    return ExistingNote(
        path=path,
        raw=raw,
        body=body,
        frontmatter_text=fm_text,
        sources=deduped,
    )


def find_notes_by_name(vault_dir: Path, name_query: str) -> list[Path]:
    """Find all .md files matching a user-typed filename query.

    Forgiving on input: accepts a stem ("Medallion"), a filename
    ("Medallion.md"), or a relative path ("concepts/Medallion[.md]"). Match is
    case-insensitive on the path's tail components.

    Returns all matches sorted by (depth, full path) — shallowest first,
    deterministic ordering for picker UIs. Skips hidden directories.
    """
    if not vault_dir.exists() or not name_query.strip():
        return []
    # Normalize: strip whitespace, strip trailing .md, split on / or \
    cleaned = name_query.strip()
    if cleaned.lower().endswith(".md"):
        cleaned = cleaned[:-3]
    # Split into path components, drop empties
    parts = [p for p in re.split(r"[\\/]+", cleaned) if p]
    if not parts:
        return []
    target_stem = parts[-1].lower()
    target_parents = [p.lower() for p in parts[:-1]]  # may be empty

    matches: list[Path] = []
    for p in vault_dir.rglob("*.md"):
        rel_parts = p.relative_to(vault_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if p.stem.lower() != target_stem:
            continue
        # If the user gave parent components, check the file's parent path
        # ends with those components (case-insensitive). Allows partial
        # specifications: "concepts/Bronze" matches a/b/concepts/Bronze.md.
        if target_parents:
            file_parents = [d.lower() for d in rel_parts[:-1]]
            if len(file_parents) < len(target_parents):
                continue
            tail = file_parents[-len(target_parents) :]
            if tail != target_parents:
                continue
        matches.append(p)
    matches.sort(key=lambda p: (len(p.relative_to(vault_dir).parts), str(p)))
    return matches


def find_existing_note(vault_dir: Path, term: str) -> Optional[Path]:
    """Find an existing .md file matching `term` (case-insensitive on stem).

    Searches the vault recursively — Obsidian vaults typically have a folder
    structure (e.g. notes/concepts/Bronze.md), so a top-level-only scan
    misses real matches.

    Case-insensitive because the model might return "bronze layer" while the
    user has "Bronze Layer.md" — same concept, just casing drift.

    Skips hidden directories (`.obsidian/`, `.trash/`, etc.) — these can
    contain template `.md` files Obsidian uses internally and we don't want
    to merge into those.

    When multiple files match (e.g. `Bronze.md` at root and `archive/Bronze.md`),
    prefers the shallowest path; ties broken alphabetically for determinism.
    """
    if not vault_dir.exists():
        return None
    target = safe_filename(term).lower()
    matches: list[Path] = []
    for p in vault_dir.rglob("*.md"):
        # Skip files inside any hidden directory — relative_to gives us
        # the path components inside the vault.
        rel_parts = p.relative_to(vault_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if p.stem.lower() == target:
            matches.append(p)
    if not matches:
        return None
    matches.sort(key=lambda p: (len(p.relative_to(vault_dir).parts), str(p)))
    return matches[0]


# ─── note writing ───────────────────────────────────────────────────────────


def _format_frontmatter(sources: list[str], updated_today: bool = True) -> str:
    """Format frontmatter with `sources:` as a YAML list and a date stamp."""
    lines = ["---"]
    if sources:
        lines.append("sources:")
        for url in sources:
            # Quote URLs — they always contain colons.
            escaped = url.replace('"', '\\"')
            lines.append(f'  - "{escaped}"')
    if updated_today:
        lines.append(f"date: {date.today().isoformat()}")
    lines.append("---")
    return "\n".join(lines)


def write_note(
    vault_dir: Path,
    title: str,
    body: str,
    sources: list[str],
    overwrite: bool = False,
    add_title_heading: bool = True,
    target_path: Optional[Path] = None,
) -> tuple[Path, bool]:
    """Write a markdown note. Returns (path, was_written).

    `sources` is written as a YAML list under `sources:`. Pass an empty list
    if there are none.

    `target_path` overrides the default (vault_dir / safe_filename(title).md).
    Used when updating an existing note whose filename differs in casing
    from `safe_filename(title)` — preserves the existing filename rather
    than creating a duplicate.
    """
    path = (
        target_path
        if target_path is not None
        else (vault_dir / f"{safe_filename(title)}.md")
    )

    if path.exists() and not overwrite:
        return path, False

    parts: list[str] = [_format_frontmatter(sources), ""]
    if add_title_heading:
        parts.append(f"# {title}")
        parts.append("")
    if body:
        parts.append(body.rstrip())
        parts.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path, True


def merge_sources(existing: list[str], new_url: str) -> list[str]:
    """Union of source URL lists, deduped, preserving order (existing first)."""
    out = list(existing)
    if new_url and new_url not in out:
        out.append(new_url)
    return out
