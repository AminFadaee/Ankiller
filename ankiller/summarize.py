#!/usr/bin/env python3
"""
summarize.py — Turn a web page into an Obsidian markdown note.

Usage:
    VAULT=~/Documents/MyVault python summarize.py URL

The vault path comes from the `VAULT` environment variable (.env supported).
"""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional

import questionary
import typer
from anthropic import Anthropic
from rich.panel import Panel

from ankiller.cli import DEFAULT_MODEL, console, resolve_api_key
from ankiller.concepts import Concept, extract_concepts, fill_concept_notes
from ankiller.download import download_image
from ankiller.fetch import load_source
from ankiller.image_context import extract_image_alt_map, is_likely_chrome
from ankiller.images import extract_images
from ankiller.obsidian import (
    ExistingNote,
    find_existing_note,
    find_notes_by_name,
    merge_sources,
    parse_existing_note,
    safe_filename,
    smart_title,
    write_note,
)
from ankiller.topics import extract_topics

MAX_CONTENT_CHARS = 60_000
MAX_IMAGES_TO_DOWNLOAD = 10

app = typer.Typer(
    add_completion=False,
    help="Turn a web page into an Obsidian markdown note.",
    rich_markup_mode="rich",
)


# ─── summary levels ──────────────────────────────────────────────────────────

SUMMARY_LEVELS: dict[str, dict] = {
    "verbatim": {
        "label": "Verbatim — preserve original structure & wording (1:1)",
        "guidance": (
            "Preserve the original structure and wording as faithfully as "
            "possible. Convert HTML structure to clean markdown — proper "
            "heading hierarchy, lists, emphasis, code blocks, tables. Do NOT "
            "paraphrase or condense. Output may approach the source length."
        ),
    },
    "detailed": {
        "label": "Detailed — comprehensive, light condensing (~70%)",
        "guidance": (
            "Comprehensive coverage of all major points and most secondary "
            "details. Light condensing only — drop pure repetition, "
            "boilerplate, and navigation chrome. Aim for ~70% of original length."
        ),
    },
    "standard": {
        "label": "Standard — main ideas with supporting context (~40%)",
        "guidance": (
            "Capture the main ideas with their essential supporting context. "
            "Drop tangents, asides, and most examples. Use lists and tables "
            "where they compress well. Aim for ~40% of original length."
        ),
    },
    "brief": {
        "label": "Brief — essential points and structure (~20%)",
        "guidance": (
            "Just the essential points and the document's structure. Use "
            "headings as scaffolding; one short paragraph or a few bullets "
            "per section. Aim for ~20% of original length."
        ),
    },
    "tldr": {
        "label": "TLDR — 3-5 bullets or a short paragraph",
        "guidance": (
            "A pure TLDR. 3-5 bullet points or 1-2 short paragraphs. Just "
            "what the reader needs to know to decide whether to read the "
            "source."
        ),
    },
}


# ─── concept linking flow ───────────────────────────────────────────────────


def _existing_marker(existing: ExistingNote) -> str:
    """Short label describing an existing note's state."""
    if existing.is_empty:
        return "empty stub"
    if existing.is_ai_placeholder:
        return f"AI placeholder, {len(existing.body):,} chars"
    return f"{len(existing.body):,} chars"


def _prompt_manual_filename_match(
    vault: Path,
    term: str,
) -> Optional[ExistingNote]:
    """Ask user to type a filename, search for it, return the chosen note.

    Returns the parsed ExistingNote if the user picks one, or None if they
    cancel / no match found / they don't pick from the multi-match list.
    None means "go back to the action menu and choose something else".
    """
    raw = questionary.text(
        f'Filename of existing note for "{term}"  '
        '(stem, e.g. "Medallion"; or with folder, e.g. "concepts/Medallion"; '
        "leave empty to cancel)",
    ).ask()
    if raw is None or not raw.strip():
        return None

    matches = find_notes_by_name(vault, raw)
    if not matches:
        console.print(f'[yellow]No notes found matching "{raw}".[/]')
        return None

    if len(matches) == 1:
        chosen = matches[0]
    else:
        choices = []
        for m in matches:
            try:
                rel = m.relative_to(vault)
            except ValueError:
                rel = m
            choices.append(questionary.Choice(str(rel), value=str(m)))
        choices.append(questionary.Choice("Cancel — none of these", value=None))
        picked = questionary.select(
            f"{len(matches)} notes match. Pick one:",
            choices=choices,
        ).ask()
        if not picked:
            return None
        chosen = Path(picked)

    return parse_existing_note(chosen)


def _build_options(
    concept: Concept,
    existing: Optional[ExistingNote],
) -> list[questionary.Choice]:
    """Build the action-menu options for one concept."""
    options: list[questionary.Choice] = []
    if concept.external_url:
        url_disp = concept.external_url[:70] + (
            "…" if len(concept.external_url) > 70 else ""
        )
        options.append(
            questionary.Choice(f"External link  →  {url_disp}", value="external")
        )

    if existing:
        options.extend(
            [
                questionary.Choice(
                    "Merge: combine existing note with content from THIS page (you'll preview)",
                    value="merge",
                ),
                questionary.Choice(
                    "Add this URL as another source (don't change body)",
                    value="add_source",
                ),
                questionary.Choice(
                    "Link to existing note as-is (no changes)", value="link_existing"
                ),
            ]
        )
    else:
        options.extend(
            [
                questionary.Choice(
                    "Empty linked note (just a title placeholder)", value="empty"
                ),
                questionary.Choice(
                    "Linked note filled with content from THIS page",
                    value="from_source",
                ),
                questionary.Choice(
                    "Linked note as AI-generated placeholder", value="placeholder"
                ),
            ]
        )

    # The escape hatch — available in both states because:
    #  - new: auto-match might've missed (different name, e.g. "Medallion" vs "Medallion Architecture")
    #  - existing: auto-match might've matched the wrong file
    options.append(
        questionary.Choice(
            "Match to a different existing note (specify filename)…",
            value="manual_match",
        )
    )
    options.extend(
        [
            questionary.Choice("Skip — leave as plain text in summary", value="skip"),
            questionary.Choice("Skip the rest", value="skip_rest"),
        ]
    )
    return options


def prompt_concept_link_choices(
    concepts: list[Concept],
    vault: Path,
) -> dict[str, dict]:
    """Walk through concepts in importance order. Returns {term: choice}.

    A `choice` always has an "action" key. Possible actions:

    For NEW notes (no existing file matched):
      external | empty | from_source | placeholder | skip

    For EXISTING notes:
      external | merge | add_source | link_existing | skip

    Plus internally: "skip_rest" causes all remaining concepts to default to "skip".
    "manual_match" is handled inline — it loops the prompt with the chosen note.

    For existing-note actions, the choice dict also carries:
      existing_path:    str (full path)
      existing_sources: list[str]
      existing_body:    str (for merge mode)
      existing_is_stub: bool
    """
    choices: dict[str, dict] = {}
    if not concepts:
        return choices

    console.print(
        f"\n[bold]Linking decisions for {len(concepts)} concept"
        f"{'s' if len(concepts) != 1 else ''}[/] (most important first):"
    )

    skip_rest = False
    for i, c in enumerate(concepts, 1):
        if skip_rest:
            choices[c.term] = {"action": "skip"}
            continue

        # Initial auto-match
        existing_path = find_existing_note(vault, c.term)
        existing: Optional[ExistingNote] = (
            parse_existing_note(existing_path) if existing_path else None
        )

        # Header (printed once per concept)
        console.print(
            f"\n[bold]{i}/{len(concepts)}[/]  "
            f"[cyan]{c.term}[/]  [dim](importance {c.importance}/10)[/]"
        )
        if c.one_line:
            console.print(f"     [dim]{c.one_line}[/]")

        # Action menu loop — re-runs only if user picks "manual_match"
        action: Optional[str] = None
        while action is None:
            if existing:
                try:
                    rel_path = existing.path.relative_to(vault)
                except ValueError:
                    rel_path = existing.path
                console.print(
                    f"     [yellow]⚠ Existing note:[/] {rel_path}  "
                    f"[dim]({_existing_marker(existing)})[/]"
                )
                preview_src = existing.body.strip()
                if preview_src:
                    preview = re.sub(r"\s+", " ", preview_src)[:160]
                    more = "…" if len(preview_src) > 160 else ""
                    console.print(f"     [dim]Preview: {preview}{more}[/]")

            picked = questionary.select(
                "How should this be handled?",
                choices=_build_options(c, existing),
            ).ask()

            if picked is None:  # ctrl-c
                skip_rest = True
                action = "skip"
                break
            if picked == "manual_match":
                # User wants to specify a filename. Resolve it; if successful,
                # loop back so they pick an action against the new match.
                resolved = _prompt_manual_filename_match(vault, c.term)
                if resolved is not None:
                    existing = resolved
                # else: existing stays as-is, menu re-renders
                continue
            action = picked

        if skip_rest:
            choices[c.term] = {"action": "skip"}
            continue
        if action == "skip_rest":
            skip_rest = True
            choices[c.term] = {"action": "skip"}
            continue

        choice: dict = {"action": action}
        if action == "external":
            choice["url"] = c.external_url
        if existing:
            choice["existing_path"] = str(existing.path)
            choice["existing_sources"] = list(existing.sources)
            choice["existing_body"] = existing.body
            choice["existing_is_stub"] = existing.is_ai_placeholder or existing.is_empty
        choices[c.term] = choice

    return choices


# ─── merge accept/reject ────────────────────────────────────────────────────


def _truncate_for_display(text: str, limit: int = 1500) -> str:
    text = text.rstrip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n…\n[truncated, {len(text) - limit:,} more chars]"


def prompt_merge_accept(
    term: str,
    existing_body: str,
    proposed_body: str,
) -> str:
    """Show existing + proposed merged content, ask user to accept/reject.

    Returns one of: "accept", "add_source", "link_existing".
    """
    console.print()
    console.print(
        Panel(
            f"[bold yellow]EXISTING NOTE BODY:[/]\n\n"
            f"{_truncate_for_display(existing_body) or '[i](empty)[/i]'}\n\n"
            f"[bold green]PROPOSED MERGED BODY:[/]\n\n"
            f"{_truncate_for_display(proposed_body) or '[i](empty)[/i]'}",
            title=f"Merge candidate: {term}",
            border_style="cyan",
        )
    )
    decision = questionary.select(
        "Accept this merge?",
        choices=[
            questionary.Choice("Yes — write the merged version", value="accept"),
            questionary.Choice(
                "No — just add this URL as a source, keep body unchanged",
                value="add_source",
            ),
            questionary.Choice(
                "No, and skip linking entirely (use plain text)", value="link_existing"
            ),
        ],
    ).ask()
    return decision or "add_source"  # ctrl-c → safe default


# ─── summary generation ─────────────────────────────────────────────────────


def generate_summary(
    client: Anthropic,
    model: str,
    source_url: str,
    source_title: str,
    source_content: str,
    selected_topics: list[dict],
    level: str,
    image_attachments: list[dict],  # [{"path": Path, "alt": str, "ordinal": int}]
    concept_choices: dict[str, dict],
    extras: dict[str, Any],
) -> str:
    """Generate the summary as markdown text. Returns the markdown body."""
    level_guidance = SUMMARY_LEVELS[level]["guidance"]
    topics_block = "\n".join(f"- {t['name']}: {t['summary']}" for t in selected_topics)

    # Linking instructions: tell the model how to render each chosen concept
    # on its first meaningful mention.
    LINKED_ACTIONS = {
        "empty",
        "from_source",
        "placeholder",
        "merge",
        "add_source",
        "link_existing",
    }
    linking_lines: list[str] = []
    for term, choice in concept_choices.items():
        action = choice["action"]
        if action == "external":
            linking_lines.append(
                f'  - "{term}" → first mention as: [{term}]({choice["url"]})'
            )
        elif action in LINKED_ACTIONS:
            wikilink = safe_filename(term)
            linking_lines.append(f'  - "{term}" → first mention as: [[{wikilink}]]')
        # action == "skip" → no entry; concept stays plain text

    linking_block = ""
    if linking_lines:
        linking_block = (
            "\nLINKING INSTRUCTIONS (use each link only on the FIRST meaningful "
            "mention; subsequent mentions stay plain text):\n"
            + "\n".join(linking_lines)
        )

    images_block = ""
    if image_attachments:
        listing_lines = []
        for att in image_attachments:
            alt_part = (
                f'  —  alt: "{att["alt"]}"' if att["alt"] else "  —  (no alt text)"
            )
            listing_lines.append(f"  [{att['ordinal']}] {att['path'].name}{alt_part}")
        listing = "\n".join(listing_lines)
        images_block = (
            "\nIMAGES AVAILABLE (in source order; alt text is your strongest signal "
            "for placement):\n" + listing + "\n\n"
            "IMAGE EMBED RULES (strict — follow exactly):\n"
            "- Use Obsidian WIKILINK embed syntax: `![[attachments/FILENAME]]` "
            "(NOT `![](path)` — wikilinks handle spaces in filenames natively).\n"
            "- Embed each image AT MOST ONCE.\n"
            "- Place each image immediately after the paragraph or section that "
            "discusses what it shows. Use the alt text as the strongest signal.\n"
            "- Maintain the source order shown by the [N] ordinals when possible.\n"
            "- SKIP any image whose subject doesn't match a topic you're covering. "
            "It is correct and expected to leave images out — embedding two "
            "relevant images is much better than five where three don't belong."
        )

    extras_block = ""
    if extras:
        extras_block = "\nEXTRA PREFERENCES:\n" + "\n".join(
            f"- {k}: {v}" for k, v in extras.items() if v
        )

    system = (
        "You are creating an Obsidian markdown note from a web page. Output "
        "ONLY the markdown — no commentary, no surrounding code fences. Begin "
        "your response directly with YAML frontmatter.\n\n"
        "FORMAT:\n"
        "- YAML frontmatter at the very top (between --- markers) with: "
        "source, title, date\n"
        "- Then a top-level # heading matching the title\n"
        "- Logical heading hierarchy below (## sections, ### subsections)\n"
        "- **bold** for key terms, *italic* for emphasis\n"
        "- Lists, tables, callouts (`> [!note]` etc) where they aid the reader\n"
        "- Pure markdown — no HTML tags"
    )

    user = f"""Create an Obsidian summary of this article.

SOURCE URL: {source_url}
SOURCE TITLE: {source_title}
TODAY: {date.today().isoformat()}

SUMMARY LEVEL: {level}
{level_guidance}

TOPICS TO COVER (only what the user selected — ignore the rest of the source):
{topics_block}
{linking_block}
{images_block}
{extras_block}

SOURCE CONTENT:
\"\"\"
{source_content[:MAX_CONTENT_CHARS]}
\"\"\"

Output the complete markdown for the note. Frontmatter first, then body.
"""

    msg = client.messages.create(
        model=model,
        max_tokens=8192,
        system=system,
        messages=[{"role": "user", "content": user}],
    )

    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:markdown|md)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    return text


# ─── main ────────────────────────────────────────────────────────────────────


@app.command()
def main(
    url: Optional[str] = typer.Argument(
        None, help="URL of the page to summarize. Omit if using --file."
    ),
    file: Optional[Path] = typer.Option(
        None, "--file", "-f", help="Local markdown file to summarize instead of a URL."
    ),
    output_name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help="Note filename (without .md). Defaults to page title.",
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Anthropic API key. Overrides env / .env."
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="Anthropic model id."),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing summary file (concept merges always overwrite when accepted).",
    ),
):
    """Summarize a web page or markdown file into an Obsidian markdown note."""
    if (url is None) == (file is None):
        console.print("[red]Specify exactly one of:[/] a URL argument OR --file PATH.")
        raise typer.Exit(2)

    key = resolve_api_key(api_key)
    client = Anthropic(api_key=key)

    # Vault from VAULT env var (or .env). resolve_api_key has already loaded .env.
    vault_str = os.environ.get("VAULT")
    if not vault_str:
        console.print(
            "[red]VAULT not set.[/] Put [bold]VAULT=/path/to/your/vault[/] in your "
            "[bold].env[/] file or environment."
        )
        raise typer.Exit(1)
    vault = Path(vault_str).expanduser()
    if not vault.exists():
        if not questionary.confirm(
            f"Vault directory {vault} doesn't exist. Create it?",
            default=True,
        ).ask():
            console.print("[yellow]Aborted.[/]")
            raise typer.Exit(0)
        vault.mkdir(parents=True)

    # 1. Load source (URL or markdown file).
    source_label = url if url else f"file://{file}"
    console.print(
        Panel.fit(
            f"[bold]summarize.py[/]  →  [cyan]{source_label}[/]", border_style="cyan"
        )
    )
    with console.status("[cyan]Loading source…[/]"):
        try:
            page = load_source(url=url, file=file)
            # Image candidates only apply to URL sources.
            image_urls_raw = (
                extract_images(url, include_meta=False, include_srcset=False)
                if url
                else []
            )
        except Exception as exc:
            console.print(f"[red]Source loading failed:[/] {exc}")
            raise typer.Exit(1)

    # `source_url` is the canonical URL we feed to every downstream function:
    # the input URL for web sources, file:// URI for local markdown files.
    source_url = page["source_url"]
    title = page["title"]
    clean_content = page["clean_text"]
    content_with_links = page["text_with_links"]
    raw_html = page["raw_html"]

    if not clean_content or len(clean_content) < 200:
        console.print(
            f"[red]Source yielded only {len(clean_content)} chars of usable text. Aborting.[/]"
        )
        raise typer.Exit(1)

    # Build {url: alt} map and apply chrome filter (drops logos, icons, etc.).
    # For local md files raw_html is empty, so alt_map will be empty too —
    # that's fine, image_urls_raw is also empty for files.
    alt_map = extract_image_alt_map(raw_html, source_url) if raw_html else {}
    image_candidates: list[dict] = []
    n_chrome_filtered = 0
    for ordinal, u in enumerate(image_urls_raw, start=1):
        alt = alt_map.get(u, "")
        if is_likely_chrome(u, alt):
            n_chrome_filtered += 1
            continue
        image_candidates.append({"url": u, "alt": alt, "ordinal": ordinal})

    chrome_note = (
        f", [dim]{n_chrome_filtered} chrome filtered[/]" if n_chrome_filtered else ""
    )
    file_note = " [dim](local file — image candidates skipped)[/]" if file else ""
    console.print(
        f"[green]✓[/] Got [bold]{len(clean_content):,}[/] chars of text"
        + (
            f", [bold]{len(image_candidates)}[/] image candidate(s){chrome_note}."
            if url
            else f"{file_note}."
        )
    )
    if title:
        console.print(f"  [dim]Source title:[/] {title}")

    # 2. Topic extraction
    with console.status("[cyan]Identifying topics…[/]"):
        try:
            topics = extract_topics(client, model, clean_content)
        except Exception as exc:
            console.print(f"[red]Topic extraction failed:[/] {exc}")
            raise typer.Exit(1)
    if not topics:
        console.print("[red]No topics found. Aborting.[/]")
        raise typer.Exit(1)

    # 3. Topic selection
    chosen_names = questionary.checkbox(
        "Which topics should the summary cover?",
        choices=[
            questionary.Choice(
                f"{t['name']}  —  {t['summary']}", value=t["name"], checked=True
            )
            for t in topics
        ],
    ).ask()
    if not chosen_names:
        console.print("[yellow]No topics selected. Bye.[/]")
        raise typer.Exit(0)
    chosen_topics = [t for t in topics if t["name"] in chosen_names]

    # 4. Summary level
    level = questionary.select(
        "Summary level?",
        choices=[
            questionary.Choice(SUMMARY_LEVELS[k]["label"], value=k)
            for k in SUMMARY_LEVELS
        ],
    ).ask()
    if not level:
        console.print("[yellow]Aborted.[/]")
        raise typer.Exit(0)

    # 5. Images
    include_images = False
    if image_candidates:
        include_images = questionary.confirm(
            f"Include images? ({len(image_candidates)} candidate(s), will download up to {MAX_IMAGES_TO_DOWNLOAD})",
            default=False,
        ).ask()

    # 6. Extras
    language = questionary.text(
        "Output language? (leave blank to match the source)",
        default="",
    ).ask()
    notes = questionary.text(
        "Any extra instructions for the summarizer? (optional)",
        default="",
    ).ask()
    extras: dict[str, Any] = {}
    if language and language.strip():
        extras["output_language"] = language.strip()
    if notes and notes.strip():
        extras["user_notes"] = notes.strip()

    # 7. Concept extraction
    with console.status("[cyan]Identifying important concepts…[/]"):
        try:
            concepts = extract_concepts(client, model, content_with_links, source_url)
        except Exception as exc:
            console.print(f"[yellow]Concept extraction failed: {exc}[/]")
            console.print("[yellow]Continuing without concept linking.[/]")
            concepts = []

    # Polish concept terms for nicer display & filenames.
    for c in concepts:
        c.term = smart_title(c.term)

    if concepts:
        console.print(
            f"[green]✓[/] Found [bold]{len(concepts)}[/] concept{'s' if len(concepts) != 1 else ''}."
        )

    # 8. Per-concept linking decisions (with existing-note detection)
    concept_choices: dict[str, dict] = (
        prompt_concept_link_choices(concepts, vault) if concepts else {}
    )

    # 9. Output filename (smart_title for nicer casing)
    summary_title = output_name or smart_title(title) if title else "Summary"
    if not summary_title:
        summary_title = "Summary"

    # 10. Download images
    image_attachments: list[dict] = []
    if include_images and image_candidates:
        attach_dir = vault / "attachments"
        candidates_to_get = image_candidates[:MAX_IMAGES_TO_DOWNLOAD]
        prefix = safe_filename(summary_title)[:30]
        with console.status(f"[cyan]Downloading {len(candidates_to_get)} image(s)…[/]"):
            for c in candidates_to_get:
                local = download_image(
                    c["url"],
                    attach_dir,
                    filename_prefix=f"{prefix}-{c['ordinal']:02d}",
                )
                if local is not None:
                    image_attachments.append(
                        {
                            "path": local,
                            "alt": c["alt"],
                            "ordinal": c["ordinal"],
                        }
                    )
        console.print(
            f"[green]✓[/] Downloaded [bold]{len(image_attachments)}[/] image(s) to {attach_dir}."
        )

    # 11. Batch-generate concept bodies (from_source + placeholder + merge in one call)
    gen_requests: list[dict] = []
    for c in concepts:
        ch = concept_choices.get(c.term, {})
        action = ch.get("action")
        if action in ("from_source", "placeholder"):
            gen_requests.append({"term": c.term, "mode": action})
        elif action == "merge":
            gen_requests.append(
                {
                    "term": c.term,
                    "mode": "merge",
                    "existing_body": ch.get("existing_body", ""),
                }
            )

    bodies: dict[str, str] = {}
    if gen_requests:
        with console.status(
            f"[cyan]Generating {len(gen_requests)} concept body/bodies…[/]"
        ):
            try:
                bodies = fill_concept_notes(
                    client=client,
                    model=model,
                    source_content=clean_content,
                    source_url=source_url,
                    requests=gen_requests,
                )
            except Exception as exc:
                console.print(f"[yellow]Concept body generation failed: {exc}[/]")
                console.print(
                    "[yellow]Affected notes will be skipped or get empty bodies.[/]"
                )

    # 12. For each merge, prompt user to accept/reject
    for c in concepts:
        ch = concept_choices.get(c.term, {})
        if ch.get("action") != "merge":
            continue
        proposed = bodies.get(c.term, "")
        if not proposed:
            console.print(
                f"[yellow]No proposed body for {c.term} — falling back to URL-only update.[/]"
            )
            ch["action"] = "add_source"
            continue
        decision = prompt_merge_accept(c.term, ch.get("existing_body", ""), proposed)
        if decision == "accept":
            pass  # keep action="merge"
        elif decision == "add_source":
            ch["action"] = "add_source"
        else:  # link_existing
            ch["action"] = "link_existing"

    # 13. Generate the summary
    with console.status("[cyan]Generating summary…[/]"):
        try:
            summary_md = generate_summary(
                client=client,
                model=model,
                source_url=source_url,
                source_title=title or summary_title,
                source_content=clean_content,
                selected_topics=chosen_topics,
                level=level,
                image_attachments=image_attachments,
                concept_choices=concept_choices,
                extras=extras,
            )
        except Exception as exc:
            console.print(f"[red]Summary generation failed:[/] {exc}")
            raise typer.Exit(1)

    # 14. Write the summary file
    summary_path = vault / f"{safe_filename(summary_title)}.md"
    if summary_path.exists() and not overwrite:
        if not questionary.confirm(
            f"{summary_path.name} already exists. Overwrite?",
            default=False,
        ).ask():
            console.print("[yellow]Aborted; existing summary kept.[/]")
            raise typer.Exit(0)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary_md.strip() + "\n", encoding="utf-8")

    # 15. Write concept notes
    written: list[tuple[str, str]] = []
    for c in concepts:
        ch = concept_choices.get(c.term, {})
        action = ch.get("action", "skip")

        if action in ("external", "skip", "link_existing"):
            continue  # no file writes

        existing_path = Path(ch["existing_path"]) if "existing_path" in ch else None
        existing_sources: list[str] = ch.get("existing_sources", [])

        if action == "empty":
            body = ""
            sources = [source_url]
            target = None
            do_overwrite = overwrite
        elif action in ("from_source", "placeholder"):
            body = bodies.get(c.term, "*Note generation failed.*")
            sources = [source_url]
            target = None
            do_overwrite = overwrite
        elif action == "merge":
            body = bodies.get(c.term, "")
            if not body:
                continue  # generation failed; we already fell back upstream
            sources = merge_sources(existing_sources, source_url)
            target = existing_path  # keep existing filename
            do_overwrite = True  # user explicitly accepted merge
        elif action == "add_source":
            body = ch.get("existing_body", "")
            sources = merge_sources(existing_sources, source_url)
            target = existing_path  # keep existing filename
            do_overwrite = True  # rewriting frontmatter — body unchanged
        else:
            continue

        path, was_written = write_note(
            vault_dir=vault,
            title=c.term,
            body=body,
            sources=sources,
            overwrite=do_overwrite,
            target_path=target,
        )
        if was_written:
            written.append((c.term, action))
        else:
            written.append((c.term, "exists, skipped"))

    # Summary report
    console.print(f"\n[green]✓ Wrote summary:[/] [bold cyan]{summary_path}[/]")
    if image_attachments:
        console.print(f"  [dim]+ {len(image_attachments)} image(s) in attachments/[/]")
    if written:
        console.print(f"\n[bold]Concept notes:[/]")
        for term, status in written:
            console.print(f"  • {term}  [dim]({status})[/]")
    elif concept_choices:
        n_external = sum(
            1 for ch in concept_choices.values() if ch["action"] == "external"
        )
        n_link_existing = sum(
            1 for ch in concept_choices.values() if ch["action"] == "link_existing"
        )
        notes = []
        if n_external:
            notes.append(f"{n_external} external link(s)")
        if n_link_existing:
            notes.append(f"{n_link_existing} linked to existing note(s)")
        if notes:
            console.print(f"\n[dim]({', '.join(notes)} — no file changes needed.)[/]")


if __name__ == "__main__":
    app()
