#!/usr/bin/env python3
"""
flashcards.py — Turn a web page into an Anki deck, agent-style.

Same flow and output as before; the building blocks live in the `ankiller`
package now and are shared with summarize.py.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import genanki
import questionary
import typer
from anthropic import Anthropic
from rich.panel import Panel
from rich.table import Table

from ankiller.agent import (
    READ_EXCERPT_TOOL,
    Done,
    make_read_excerpt_handler,
    run_agent_loop,
)
from ankiller.cli import DEFAULT_MODEL, console, resolve_api_key
from ankiller.download import download_image
from ankiller.fetch import load_source
from ankiller.images import extract_images
from ankiller.render import md_to_html
from ankiller.topics import extract_topics

MAX_CONTENT_CHARS = 60_000
MAX_AGENT_TURNS = 12
DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

app = typer.Typer(
    add_completion=False,
    help="Turn a web page into an Anki deck — agent-style.",
    rich_markup_mode="rich",
)


# ─── cards-per-topic suggestion ─────────────────────────────────────────────


def suggest_cards_per_topic(num_topics: int, num_styles: int) -> int:
    """Pick a sensible default so the deck total lands in roughly 25-50 cards.

    More topics → fewer per topic (so the total stays manageable).
    More card styles → small bump (give each style room to appear).
    """
    if num_topics <= 2:
        base = 8
    elif num_topics <= 4:
        base = 6
    elif num_topics <= 6:
        base = 5
    else:
        base = 4
    if num_styles >= 5:
        base += 2
    elif num_styles >= 3:
        base += 1
    return min(base, 12)


# ─── agentic card generation ────────────────────────────────────────────────

CARD_TYPE_GUIDE = {
    "qa_descriptive": "Descriptive question, descriptive answer (good for explanation cards).",
    "short_q_long_a": "Short, focused question with a detailed/explanatory answer.",
    "reverse": "Add a reversed twin (back→front) for term-style cards.",
    "cloze": "Cloze deletion using {{c1::answer}} / {{c2::other}} markers in the text field.",
    "definition": "Term → definition pairs.",
    "compare": "Compare/contrast cards (X vs Y, similarities & differences).",
}

SAVE_CARDS_TOOL = {
    "name": "save_cards",
    "description": (
        "Submit the final list of flashcards. Call this exactly once when you "
        "are done. After this is called, the agent loop ends."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "cards": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["basic", "basic_reverse", "cloze"],
                        },
                        "topic": {"type": "string"},
                        "front": {
                            "type": "string",
                            "description": "For basic / basic_reverse. Markdown allowed.",
                        },
                        "back": {
                            "type": "string",
                            "description": "For basic / basic_reverse. Markdown allowed.",
                        },
                        "text": {
                            "type": "string",
                            "description": "For cloze: contains {{c1::...}} markers. Markdown allowed.",
                        },
                        "extra": {
                            "type": "string",
                            "description": "Optional. Extra info shown on the back. Markdown allowed.",
                        },
                        "image_url": {
                            "type": "string",
                            "description": "Optional. One image URL from the candidate list.",
                        },
                    },
                    "required": ["type", "topic"],
                },
            }
        },
        "required": ["cards"],
    },
}


def generate_cards_agentic(
    client: Anthropic,
    model: str,
    content: str,
    topics: list[dict],
    card_styles: list[str],
    cards_per_topic: int,
    include_images: bool,
    image_urls: list[str],
    extras: dict[str, Any],
) -> list[dict]:
    """Run a tool-use loop: Claude can read_excerpt as needed, then save_cards once."""
    topics_block = "\n".join(f"- {t['name']}: {t['summary']}" for t in topics)
    styles_block = "\n".join(f"- {s}: {CARD_TYPE_GUIDE.get(s, s)}" for s in card_styles)

    images_block = ""
    if include_images and image_urls:
        shown = image_urls[:25]
        images_block = (
            "\nCANDIDATE IMAGE URLS (you may attach at most one per card via image_url; "
            "leave it off entirely if no image genuinely helps):\n"
            + "\n".join(f"  - {u}" for u in shown)
        )

    extras_block = ""
    if extras:
        extras_block = "\nEXTRA PREFERENCES:\n" + "\n".join(
            f"- {k}: {v}" for k, v in extras.items() if v
        )

    system = (
        "You are an expert flashcard author building an Anki deck. Make cards that "
        "are atomic (one fact each), unambiguous, and self-contained. Prefer clear, "
        "plain language. Avoid yes/no questions. For cloze cards, hide the most "
        "informative term — never trivial words.\n\n"
        "FORMATTING: Card text fields (front, back, text, extra) accept MARKDOWN — "
        "use **bold**, *italic*, `code`, fenced code blocks, lists, and tables when "
        "they aid comprehension. They will be rendered to HTML for Anki. Do NOT "
        "output raw HTML.\n\n"
        "TOOLS:\n"
        "  • read_excerpt(start, end) — re-check a slice of the source text\n"
        "  • save_cards(cards) — commit the final list (call exactly once at the end)\n"
        "Use read_excerpt only when you genuinely need to verify a specific fact."
    )

    user = f"""Build roughly {cards_per_topic} flashcards per topic from the source below.

TOPICS TO COVER:
{topics_block}

CARD STYLES TO MIX:
{styles_block}
{extras_block}
{images_block}

CARD SHAPE RULES:
- type="basic" → fill front + back
- type="basic_reverse" → fill front + back (a reversed sibling card will be auto-generated)
- type="cloze" → fill text (with {{{{c1::answer}}}} markers); leave front/back empty
- topic must match one of the topic names above
- image_url is optional; only attach when the image meaningfully aids recall

When you're done, call save_cards exactly once.

SOURCE CONTENT (length = {len(content)} chars):
\"\"\"
{content[:MAX_CONTENT_CHARS]}
\"\"\"
"""

    def on_excerpt(start: int, end: int, length: int) -> None:
        console.print(f"[dim]  ↳ read_excerpt({start}:{end}) → {length} chars[/]")

    def save_cards_handler(tu_input: dict) -> Done:
        cards = tu_input.get("cards", [])
        console.print(f"[green]  ↳ save_cards({len(cards)} cards)[/]")
        return Done(value=cards, ack=f"Saved {len(cards)} cards.")

    def on_text(text: str) -> None:
        console.print(
            f"[dim italic]agent: {text[:200]}{'…' if len(text) > 200 else ''}[/]"
        )

    return run_agent_loop(
        client=client,
        model=model,
        system=system,
        user_message=user,
        tools=[READ_EXCERPT_TOOL, SAVE_CARDS_TOOL],
        handlers={
            "read_excerpt": make_read_excerpt_handler(content, on_call=on_excerpt),
            "save_cards": save_cards_handler,
        },
        on_text=on_text,
        max_turns=MAX_AGENT_TURNS,
    )


# ─── template loading & deck building ───────────────────────────────────────


@dataclass
class CardModels:
    basic: genanki.Model
    basic_reverse: genanki.Model
    cloze: genanki.Model


def _read(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Template file missing: {path}")
    return path.read_text(encoding="utf-8")


def _stable_id(seed: str, mod: int = 10**10) -> int:
    return int(hashlib.sha1(seed.encode()).hexdigest(), 16) % mod


def load_models(templates_dir: Path, scope: Optional[str] = None) -> CardModels:
    """Build the three genanki Models from the templates/ directory.

    Layout expected:
      templates/
        basic/        front.html  back.html  style.css
        basic_reverse/forward_front.html  forward_back.html
                      reverse_front.html  reverse_back.html  style.css
        cloze/        front.html  back.html  style.css

    `scope`: when None (default), uses the historical hardcoded model IDs and
    names ("Basic (flashcards.py)", id 1607392319, etc.). When set to a
    string, the model IDs are derived from a hash of (scope, role) and the
    names are suffixed with the scope. Use this when generating a deck that
    will be imported alongside other decks where ID collisions might cause
    Anki's "Cloze notetypes cannot be merged with regular notetypes" error.

    Note: changing scope between exports of the SAME deck means Anki will
    create new note-types each time. For improve_flashcards.py we use the
    deck name as scope, which is stable across reruns.
    """
    if not templates_dir.is_dir():
        raise FileNotFoundError(f"Templates directory not found: {templates_dir}")

    basic_dir = templates_dir / "basic"
    rev_dir = templates_dir / "basic_reverse"
    cloze_dir = templates_dir / "cloze"

    if scope is None:
        # Legacy hardcoded IDs and names — kept for backward compatibility
        # with decks already imported into users' Anki collections.
        basic_id = 1607392319
        basic_rev_id = 1607392320
        cloze_id = 998877661
        basic_name = "Basic (flashcards.py)"
        basic_rev_name = "Basic+Reverse (flashcards.py)"
        cloze_name = "Cloze (flashcards.py)"
    else:
        # Scoped IDs derived from the scope string. Stable across reruns of
        # the same scope, but deck-A's Basic model won't collide with
        # deck-B's Cloze model.
        basic_id = _stable_id(f"flashcards.py:basic:{scope}")
        basic_rev_id = _stable_id(f"flashcards.py:basic_reverse:{scope}")
        cloze_id = _stable_id(f"flashcards.py:cloze:{scope}")
        basic_name = f"Basic — {scope}"
        basic_rev_name = f"Basic+Reverse — {scope}"
        cloze_name = f"Cloze — {scope}"

    basic = genanki.Model(
        basic_id,
        basic_name,
        fields=[
            {"name": "Front"},
            {"name": "Back"},
            {"name": "Image"},
            {"name": "Topic"},
        ],
        templates=[
            {
                "name": "Card 1",
                "qfmt": _read(basic_dir / "front.html"),
                "afmt": _read(basic_dir / "back.html"),
            }
        ],
        css=_read(basic_dir / "style.css"),
    )

    basic_reverse = genanki.Model(
        basic_rev_id,
        basic_rev_name,
        fields=[
            {"name": "Front"},
            {"name": "Back"},
            {"name": "Image"},
            {"name": "Topic"},
        ],
        templates=[
            {
                "name": "Forward",
                "qfmt": _read(rev_dir / "forward_front.html"),
                "afmt": _read(rev_dir / "forward_back.html"),
            },
            {
                "name": "Reverse",
                "qfmt": _read(rev_dir / "reverse_front.html"),
                "afmt": _read(rev_dir / "reverse_back.html"),
            },
        ],
        css=_read(rev_dir / "style.css"),
    )

    cloze = genanki.Model(
        cloze_id,
        cloze_name,
        model_type=genanki.Model.CLOZE,
        fields=[
            {"name": "Text"},
            {"name": "Extra"},
            {"name": "Image"},
            {"name": "Topic"},
        ],
        templates=[
            {
                "name": "Cloze",
                "qfmt": _read(cloze_dir / "front.html"),
                "afmt": _read(cloze_dir / "back.html"),
            }
        ],
        css=_read(cloze_dir / "style.css"),
    )

    return CardModels(basic=basic, basic_reverse=basic_reverse, cloze=cloze)


def build_deck(
    deck_name: str,
    cards: list[dict],
    image_urls: list[str],
    download_images_to: Optional[Path],
    models: CardModels,
) -> tuple[genanki.Deck, list[str]]:
    """Build the deck. Markdown fields are rendered to HTML before storage."""
    deck = genanki.Deck(_stable_id("deck:" + deck_name), deck_name)
    media_paths: list[str] = []
    url_to_local: dict[str, str] = {}

    if download_images_to is not None:
        download_images_to.mkdir(parents=True, exist_ok=True)
        wanted = {c.get("image_url") for c in cards if c.get("image_url")}
        wanted &= set(image_urls)  # restrict to candidates we offered
        if wanted:
            console.print(f"[cyan]Downloading {len(wanted)} image(s)…[/]")
        for u in wanted:
            local = download_image(u, download_images_to)
            if local is not None:
                url_to_local[u] = local.name
                media_paths.append(str(local))

    for card in cards:
        ctype = card.get("type", "basic")
        topic = card.get("topic", "")
        img_url = card.get("image_url") or ""
        image_html = (
            f'<img src="{url_to_local[img_url]}">' if img_url in url_to_local else ""
        )

        # Coerce malformed cloze (no markers) to basic so the card still works
        if ctype == "cloze" and "{{c" not in (card.get("text") or ""):
            ctype = "basic"
            card.setdefault("front", "Cloze content (malformed marker)")
            card["back"] = card.get("back") or card.get("text", "")

        if ctype == "cloze":
            note = genanki.Note(
                model=models.cloze,
                fields=[
                    md_to_html(card.get("text", "")),
                    md_to_html(card.get("extra", "")),
                    image_html,
                    topic,
                ],
            )
        elif ctype == "basic_reverse":
            note = genanki.Note(
                model=models.basic_reverse,
                fields=[
                    md_to_html(card.get("front", "")),
                    md_to_html(card.get("back", "")),
                    image_html,
                    topic,
                ],
            )
        else:
            note = genanki.Note(
                model=models.basic,
                fields=[
                    md_to_html(card.get("front", "")),
                    md_to_html(card.get("back", "")),
                    image_html,
                    topic,
                ],
            )
        deck.add_note(note)

    return deck, media_paths


# ─── interactive flow ───────────────────────────────────────────────────────


def _preview_cards(cards: list[dict], n: int = 8) -> None:
    table = Table(
        title=f"Preview — first {min(n, len(cards))} of {len(cards)} cards",
        show_lines=True,
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Type", style="cyan", width=14)
    table.add_column("Topic", style="magenta", width=22)
    table.add_column("Card")
    for i, c in enumerate(cards[:n], 1):
        if c.get("type") == "cloze":
            body = (c.get("text", "") or "")[:160]
        else:
            front = c.get("front", "") or ""
            back = c.get("back", "") or ""
            body = f"[bold]Q:[/] {front[:80]}\n[bold]A:[/] {back[:80]}"
        img = " 🖼" if c.get("image_url") else ""
        table.add_row(
            str(i), c.get("type", "basic") + img, c.get("topic", "")[:22], body
        )
    console.print(table)


@app.command()
def main(
    url: Optional[str] = typer.Argument(
        None, help="URL of the page to turn into flashcards. Omit if using --file."
    ),
    file: Optional[Path] = typer.Option(
        None, "--file", "-f", help="Local markdown file to use instead of a URL."
    ),
    output: Path = typer.Option(
        Path("deck.apkg"), "--output", "-o", help="Output .apkg path."
    ),
    deck_name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help="Deck name. Defaults to the page title (asked interactively).",
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Anthropic API key. Overrides env / .env."
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="Anthropic model id."),
    templates_dir: Path = typer.Option(
        DEFAULT_TEMPLATES_DIR, "--templates", help="Directory of card templates."
    ),
):
    """Read a URL or local markdown file and turn it into an Anki deck, agent-style."""
    if (url is None) == (file is None):
        console.print("[red]Specify exactly one of:[/] a URL argument OR --file PATH.")
        raise typer.Exit(2)

    key = resolve_api_key(api_key)
    client = Anthropic(api_key=key)

    try:
        models = load_models(templates_dir)
    except FileNotFoundError as exc:
        console.print(f"[red]Template error:[/] {exc}")
        raise typer.Exit(1)

    # 1. Load source (URL or file)
    source_label = url if url else f"file://{file}"
    console.print(
        Panel.fit(
            f"[bold]flashcards.py[/]  →  [cyan]{source_label}[/]", border_style="cyan"
        )
    )
    with console.status("[cyan]Loading source…[/]"):
        try:
            page = load_source(url=url, file=file)
            # Images: only fetch from URL sources. Local md files don't have
            # meaningful remote images for us to download.
            image_urls = (
                extract_images(url, include_meta=False, include_srcset=False)
                if url
                else []
            )
        except Exception as exc:
            console.print(f"[red]Source loading failed:[/] {exc}")
            raise typer.Exit(1)
    title = page["title"]
    content = page["clean_text"]
    if not content or len(content) < 200:
        console.print(
            f"[red]Source yielded only {len(content)} chars of usable text. Aborting.[/]"
        )
        raise typer.Exit(1)
    console.print(
        f"[green]✓[/] Got [bold]{len(content):,}[/] chars of text"
        + (
            f", and {len(image_urls)} images."
            if url
            else " (local file — images skipped)."
        )
    )
    if title:
        console.print(f"  [dim]Source title:[/] {title}")

    # 2. Topic extraction
    with console.status("[cyan]Asking Claude to identify topics…[/]"):
        try:
            topics = extract_topics(client, model, content)
        except Exception as exc:
            console.print(f"[red]Topic extraction failed:[/] {exc}")
            raise typer.Exit(1)
    if not topics:
        console.print("[red]No topics found. Aborting.[/]")
        raise typer.Exit(1)

    # 3. Topic selection
    chosen_names = questionary.checkbox(
        "Which topics should I focus on?",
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

    # 4. Card style selection
    chosen_styles = questionary.checkbox(
        "Which kinds of flashcards do you want? (mix freely)",
        choices=[
            questionary.Choice(
                "Descriptive Q  →  descriptive A", value="qa_descriptive", checked=True
            ),
            questionary.Choice(
                "Short Q  →  detailed/explanatory A",
                value="short_q_long_a",
                checked=True,
            ),
            questionary.Choice("Reverse cards (back ⇄ front)", value="reverse"),
            questionary.Choice(
                "Cloze deletion ({{c1::…}})", value="cloze", checked=True
            ),
            questionary.Choice("Term  →  definition", value="definition"),
            questionary.Choice("Compare / contrast", value="compare"),
        ],
    ).ask()
    if not chosen_styles:
        chosen_styles = ["qa_descriptive"]

    # 5. Images?
    include_images = False
    if image_urls:
        include_images = questionary.confirm(
            f"Include images from the page? ({len(image_urls)} candidates available)",
            default=False,
        ).ask()

    # 6. Cards-per-topic
    suggested = suggest_cards_per_topic(len(chosen_topics), len(chosen_styles))
    estimated_total = suggested * len(chosen_topics)
    per_topic_str = questionary.text(
        f"Roughly how many cards per topic? "
        f"(suggested: {suggested} → ≈{estimated_total} total cards across "
        f"{len(chosen_topics)} topic{'s' if len(chosen_topics) != 1 else ''})",
        default=str(suggested),
        validate=lambda v: v.isdigit() and 1 <= int(v) <= 30,
    ).ask()
    cards_per_topic = int(per_topic_str)

    # 7. Difficulty / language / extras
    difficulty = questionary.select(
        "What level should these be pitched at?",
        choices=["beginner", "intermediate", "advanced", "no preference"],
        default="intermediate",
    ).ask()
    language = questionary.text(
        "Output language? (leave blank to match the source)", default=""
    ).ask()
    notes = questionary.text(
        "Any extra instructions for the agent? (optional, free text)", default=""
    ).ask()

    extras: dict[str, Any] = {}
    if difficulty and difficulty != "no preference":
        extras["difficulty"] = difficulty
    if language and language.strip():
        extras["output_language"] = language.strip()
    if notes and notes.strip():
        extras["user_notes"] = notes.strip()

    # 8. Deck name
    if deck_name:
        final_deck_name = deck_name
    else:
        title_default = (
            title[:80].strip() if title else ""
        ) or f"Flashcards — {chosen_topics[0]['name'][:50]}"
        final_deck_name = questionary.text("Deck name?", default=title_default).ask()

    # 9. Run the agent
    console.print()
    console.print(
        Panel.fit(
            f"Topics: [bold]{len(chosen_topics)}[/]   "
            f"Styles: [bold]{', '.join(chosen_styles)}[/]\n"
            f"Per topic: [bold]~{cards_per_topic}[/]   "
            f"Images: [bold]{'yes' if include_images else 'no'}[/]   "
            f"Model: [bold]{model}[/]",
            title="Running agent",
            border_style="cyan",
        )
    )

    try:
        cards = generate_cards_agentic(
            client=client,
            model=model,
            content=content,
            topics=chosen_topics,
            card_styles=chosen_styles,
            cards_per_topic=cards_per_topic,
            include_images=include_images,
            image_urls=image_urls,
            extras=extras,
        )
    except Exception as exc:
        console.print(f"[red]Agent failed:[/] {exc}")
        raise typer.Exit(1)

    if not cards:
        console.print("[red]Agent returned 0 cards. Aborting.[/]")
        raise typer.Exit(1)

    console.print(f"\n[green]✓[/] Agent produced [bold]{len(cards)}[/] cards.\n")
    _preview_cards(cards)

    if not questionary.confirm(f"Build {output}?", default=True).ask():
        console.print("[yellow]OK, not writing the file.[/]")
        raise typer.Exit(0)

    # 10. Build the deck
    with tempfile.TemporaryDirectory() as tmp:
        media_dir = Path(tmp) / "media" if include_images else None
        deck, media = build_deck(final_deck_name, cards, image_urls, media_dir, models)
        pkg = genanki.Package(deck)
        if media:
            pkg.media_files = media
        output.parent.mkdir(parents=True, exist_ok=True)
        pkg.write_to_file(str(output))

    console.print(
        f"\n[green]✓ Wrote[/] [bold cyan]{output}[/]  ({output.stat().st_size:,} bytes)"
    )
    console.print("[dim]Open it in Anki: File → Import…[/]")


if __name__ == "__main__":
    app()
