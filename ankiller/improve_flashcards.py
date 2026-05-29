#!/usr/bin/env python3
"""
improve_flashcards.py — Improve an existing Anki deck while preserving review
schedules (via stable note GUIDs).

Usage:
    python improve_flashcards.py path/to/deck.apkg
    python improve_flashcards.py deck.apkg --source-url https://example.com/article
    python improve_flashcards.py deck.apkg --source-file ~/notes/article.md

After running, import the new .apkg into Anki. Anki matches notes by GUID,
so existing notes are updated in place — review history and schedules stay
intact. Newly-added notes start with no history. Deleted cards are dropped.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# Reuse the existing card models from flashcards.py.
import flashcards as flashcards_mod
import questionary
import typer
from anthropic import Anthropic
from rich.panel import Panel
from rich.table import Table

from ankiller.apkg_io import ApkgNote, read_apkg, resolve_model_name, write_apkg
from ankiller.cli import DEFAULT_MODEL, console, resolve_api_key
from ankiller.fetch import load_source
from ankiller.improve import ChangePlan, apply_plan, detect_topic, plan_improvements

app = typer.Typer(
    add_completion=False,
    help="Improve an existing Anki deck while preserving its review schedule.",
    rich_markup_mode="rich",
)


def _build_genanki_models_lookup(scope: str) -> dict[str, "genanki.Model"]:  # type: ignore
    """Construct a name → genanki.Model map covering every alias we expect.

    `scope` (typically the deck name) ensures the model IDs in the OUTPUT
    .apkg are unique to this deck — preventing Anki's
    "Cloze notetypes cannot be merged with regular notetypes" error when
    the deck's existing model IDs in the user's collection happen to
    collide with our hardcoded ones.
    """
    models = flashcards_mod.load_models(
        flashcards_mod.DEFAULT_TEMPLATES_DIR, scope=scope
    )
    # The OUTPUT model names are the scoped ones. We register them here so
    # write_apkg can find the genanki.Model object given a note's
    # model_name. After _normalize_models runs, every note's model_name will
    # be one of these three.
    return {
        f"Basic — {scope}": models.basic,
        f"Basic+Reverse — {scope}": models.basic_reverse,
        f"Cloze — {scope}": models.cloze,
    }


def _scoped_model_names(scope: str) -> list[str]:
    """Just the canonical scoped model names — used for normalization mapping."""
    return [f"Basic — {scope}", f"Basic+Reverse — {scope}", f"Cloze — {scope}"]


def _normalize_models(
    notes: list[ApkgNote], available_local: list[str]
) -> list[ApkgNote]:
    """Map every note's model_name to a locally-supported one.

    If a note's model_name isn't already in `available_local`, we run
    `resolve_model_name` to find the closest match. Notes whose model can't
    be resolved are reported and dropped — the user is told.
    """
    normalized: list[ApkgNote] = []
    skipped_models: dict[str, int] = {}
    for n in notes:
        if n.model_name in available_local:
            normalized.append(n)
            continue
        resolved = resolve_model_name(n.model_name, available_local)
        if resolved is None:
            skipped_models[n.model_name] = skipped_models.get(n.model_name, 0) + 1
            continue
        normalized.append(
            ApkgNote(
                guid=n.guid,
                model_name=resolved,
                fields=n.fields,
                tags=n.tags,
                deck_name=n.deck_name,
            )
        )
    if skipped_models:
        console.print("[yellow]Some notes had unrecognized models and were skipped:[/]")
        for mname, count in skipped_models.items():
            console.print(f"  • {mname}: {count} note(s)")
    return normalized


def _print_plan_preview(plan: ChangePlan, original_notes: list[ApkgNote]) -> None:
    """Print a structured preview of what the plan will do."""
    by_guid = {n.guid: n for n in original_notes}

    n_update = len(plan.by_kind("update"))
    n_delete = len(plan.by_kind("delete"))
    n_add = len(plan.by_kind("add"))
    n_retag = len(plan.by_kind("retag"))

    table = Table(title="Change plan summary", show_header=True, header_style="bold")
    table.add_column("Operation", style="cyan")
    table.add_column("Count", justify="right")
    table.add_row("Update (in-place edit)", str(n_update))
    table.add_row("Delete (loses progress)", str(n_delete) if n_delete else "[dim]0[/]")
    table.add_row("Add (no review history yet)", str(n_add) if n_add else "[dim]0[/]")
    table.add_row("Retag", str(n_retag) if n_retag else "[dim]0[/]")
    console.print(table)

    if plan.deck_name:
        console.print(f"\n[bold]Deck rename:[/] [dim]→[/] {plan.deck_name}")
    if plan.rationale:
        console.print(f"\n[bold]Rationale:[/] {plan.rationale}")

    # Show a few example previews per kind. Updates first since they're the
    # most informative.
    def show_examples(kind: str, ops: list, n: int = 3) -> None:
        if not ops:
            return
        console.print(
            f"\n[bold cyan]Sample {kind}s ({min(n, len(ops))} of {len(ops)}):[/]"
        )
        for op in ops[:n]:
            note = by_guid.get(op.guid) if op.guid else None
            if op.kind == "update" and note:
                console.print(
                    Panel(
                        _diff_preview(note, op),
                        title=f"update · {op.reason or '(no reason)'}",
                        border_style="cyan",
                        expand=False,
                    )
                )
            elif op.kind == "delete" and note:
                front_field = next(iter(note.fields.values()), "")
                console.print(
                    Panel(
                        f"[red]DELETE[/] {note.model_name}: {front_field[:120]}\n"
                        f"reason: {op.reason}",
                        border_style="red",
                        expand=False,
                    )
                )
            elif op.kind == "add":
                preview = "\n".join(
                    f"  {k}: {v[:120]}" for k, v in (op.new_fields or {}).items()
                )
                console.print(
                    Panel(
                        f"[green]ADD[/] ({op.new_model})\n{preview}\nreason: {op.reason}",
                        border_style="green",
                        expand=False,
                    )
                )
            elif op.kind == "retag" and note:
                console.print(
                    Panel(
                        f"tags: {note.tags} → {op.new_tags}\nreason: {op.reason}",
                        title="retag",
                        border_style="yellow",
                        expand=False,
                    )
                )

    show_examples("update", plan.by_kind("update"))
    show_examples("delete", plan.by_kind("delete"), n=5)  # show all if few
    show_examples("add", plan.by_kind("add"), n=5)
    show_examples("retag", plan.by_kind("retag"))


def _diff_preview(note: ApkgNote, op) -> str:
    """Render an update op as a readable before/after."""
    lines = [f"[dim]guid:[/] {note.guid[:24]}…"]
    if op.new_model and op.new_model != note.model_name:
        lines.append(f"[dim]model:[/] {note.model_name} [yellow]→[/] {op.new_model}")
    if op.new_fields:
        for fname, new_val in op.new_fields.items():
            old_val = note.fields.get(fname, "")
            if old_val == new_val:
                continue
            old_short = (old_val[:120] + "…") if len(old_val) > 120 else old_val
            new_short = (new_val[:120] + "…") if len(new_val) > 120 else new_val
            lines.append(f"[red]- {fname}: {old_short}[/]")
            lines.append(f"[green]+ {fname}: {new_short}[/]")
    if op.new_tags is not None and op.new_tags != note.tags:
        lines.append(f"[dim]tags:[/] {note.tags} [yellow]→[/] {op.new_tags}")
    return "\n".join(lines)


def _ask_grounding_mode() -> str:
    """Three-way prompt: optional source, AI knowledge, or cards-only."""
    return (
        questionary.select(
            "What should ground the improvements?",
            choices=[
                questionary.Choice(
                    "An optional URL or markdown file (you'll provide it next)",
                    value="source",
                ),
                questionary.Choice(
                    "Claude's general knowledge (riskier — can introduce new errors)",
                    value="general_knowledge",
                ),
                questionary.Choice(
                    "Just the cards themselves (clarity/redundancy fixes only)",
                    value="none",
                ),
            ],
        ).ask()
        or "none"
    )


@app.command()
def main(
    deck_path: Path = typer.Argument(
        ..., help="Path to the existing .apkg to improve."
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output .apkg path. Defaults to <deck>.improved.apkg.",
    ),
    source_url: Optional[str] = typer.Option(
        None,
        "--source-url",
        help="URL to use as ground truth. Skips the grounding-mode prompt.",
    ),
    source_file: Optional[Path] = typer.Option(
        None,
        "--source-file",
        help="Markdown file to use as ground truth. Skips the prompt.",
    ),
    directive: Optional[str] = typer.Option(
        None,
        "--directive",
        "-d",
        help="Free-form instruction for the planner (e.g. 'merge factual cards, keep concept ones').",
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Anthropic API key. Overrides env / .env."
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="Anthropic model id."),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip approval for destructive operations (deletes/adds). Use with care.",
    ),
):
    """Improve an existing flashcard deck while preserving review schedules."""
    if not deck_path.exists():
        console.print(f"[red]Deck not found:[/] {deck_path}")
        raise typer.Exit(1)
    if source_url and source_file:
        console.print("[red]Pass at most one of --source-url / --source-file.[/]")
        raise typer.Exit(2)

    key = resolve_api_key(api_key)
    client = Anthropic(api_key=key)

    # 1. Read the existing deck
    console.print(
        Panel.fit(
            f"[bold]improve_flashcards.py[/]  →  [cyan]{deck_path}[/]",
            border_style="cyan",
        )
    )
    with console.status("[cyan]Reading deck…[/]"):
        try:
            deck = read_apkg(deck_path)
        except Exception as exc:
            console.print(f"[red]Failed to read deck:[/] {exc}")
            raise typer.Exit(1)
    console.print(
        f"[green]✓[/] Loaded [bold]{len(deck.notes)}[/] note(s) from deck '[bold]{deck.name}[/]'."
    )

    # 2. Normalize models against locally-available templates
    # Use the deck name as scope so the OUTPUT models are uniquely IDed for
    # this deck — avoids collision-on-import with Cloze/Basic models the
    # user already has in their Anki collection.
    scope = deck.name or "improved-deck"
    genanki_lookup = _build_genanki_models_lookup(scope)
    available_local = list(genanki_lookup.keys())
    notes = _normalize_models(deck.notes, available_local)
    if not notes:
        console.print("[red]No notes with supported models — nothing to improve.[/]")
        raise typer.Exit(1)

    # 3. Detect topic
    with console.status("[cyan]Identifying deck topic…[/]"):
        try:
            topic = detect_topic(client, model, notes)
        except Exception as exc:
            console.print(f"[yellow]Topic detection failed: {exc}. Using fallback.[/]")
            topic = type(  # tiny adhoc TopicSummary; avoids import dance
                "T",
                (),
                {"title": deck.name, "description": ""},
            )()
    console.print(f"[bold]Topic detected:[/] {topic.title}")
    if topic.description:
        console.print(f"  [dim]{topic.description}[/]")

    # 4. Determine grounding mode
    if source_url or source_file:
        grounding_mode = "source"
    else:
        grounding_mode = _ask_grounding_mode()

    source_content: Optional[str] = None
    if grounding_mode == "source":
        # Prompt for the source if not provided via CLI
        if not source_url and not source_file:
            choice_kind = questionary.select(
                "Source type?",
                choices=[
                    questionary.Choice("URL", value="url"),
                    questionary.Choice("Markdown file", value="file"),
                    questionary.Choice(
                        "Cancel — fall back to no source", value="cancel"
                    ),
                ],
            ).ask()
            if choice_kind == "cancel" or choice_kind is None:
                grounding_mode = "none"
            elif choice_kind == "url":
                source_url = questionary.text("URL?").ask() or None
                if not source_url:
                    grounding_mode = "none"
            else:
                fp = questionary.text("File path?").ask() or ""
                source_file = Path(fp).expanduser() if fp else None
                if not source_file:
                    grounding_mode = "none"

        if grounding_mode == "source":
            with console.status("[cyan]Loading source for grounding…[/]"):
                try:
                    page = load_source(url=source_url, file=source_file)
                    source_content = page["clean_text"]
                    console.print(
                        f"[green]✓[/] Loaded grounding source: "
                        f"{len(source_content):,} chars from {page['source_url']}"
                    )
                except Exception as exc:
                    console.print(
                        f"[yellow]Source load failed: {exc}. Falling back to no source.[/]"
                    )
                    grounding_mode = "none"

    # 5. Plan improvements
    n_batches_estimate = (len(notes) + 49) // 50  # mirror improve.BATCH_SIZE
    if n_batches_estimate > 1:
        console.print(
            f"\n[bold]Planning improvements[/] [dim](mode: {grounding_mode}, "
            f"~{n_batches_estimate} batch{'es' if n_batches_estimate != 1 else ''} "
            f"of 50 cards)[/]…"
        )
    else:
        console.print(
            f"\n[bold]Planning improvements[/] [dim](mode: {grounding_mode})[/]…"
        )

    def _on_batch(done: int, total: int) -> None:
        console.print(f"  [dim]Batch {done}/{total} complete.[/]")

    try:
        plan = plan_improvements(
            client=client,
            model=model,
            notes=notes,
            topic=topic,
            available_models=available_local,
            grounding_mode=grounding_mode,  # type: ignore[arg-type]
            source_content=source_content,
            user_directive=directive,
            progress_cb=_on_batch if n_batches_estimate > 1 else None,
        )
    except Exception as exc:
        console.print(f"[red]Planning failed:[/] {exc}")
        raise typer.Exit(1)

    if not plan.ops:
        console.print("[yellow]The planner returned no changes. Nothing to do.[/]")
        raise typer.Exit(0)

    # 6. Show preview
    console.print("")
    _print_plan_preview(plan, notes)

    # 7. Approval gate for destructive ops (deletes + adds + model changes)
    n_destructive = (
        len(plan.by_kind("delete"))
        + len(plan.by_kind("add"))
        + sum(
            1
            for op in plan.by_kind("update")
            if op.new_model
            and any(n.guid == op.guid and n.model_name != op.new_model for n in notes)
        )
    )
    if n_destructive > 0 and not yes:
        console.print(
            f"\n[yellow]This plan has {n_destructive} destructive change(s) "
            "(delete / add / model change).[/]"
        )
        approved = questionary.confirm(
            "Apply the plan and write the new deck?",
            default=True,
        ).ask()
        if not approved:
            console.print("[yellow]Aborted. No file written.[/]")
            raise typer.Exit(0)

    # 8. Apply plan
    new_notes = apply_plan(notes, plan)
    new_deck_name = plan.deck_name or deck.name

    # 9. Write
    if output is None:
        # Default: <stem>.improved.apkg next to the input
        output = deck_path.with_name(f"{deck_path.stem}.improved.apkg")
    try:
        write_apkg(
            output_path=output,
            deck_name=new_deck_name,
            notes=new_notes,
            genanki_models=genanki_lookup,
            description=deck.description,
        )
    except Exception as exc:
        console.print(f"[red]Write failed:[/] {exc}")
        raise typer.Exit(1)

    # 10. Done — report and remind about import semantics
    console.print(f"\n[green]✓ Wrote improved deck:[/] [bold cyan]{output}[/]")
    console.print(
        f"  [dim]{len(new_notes)} note(s) — "
        f"{len(plan.by_kind('update'))} updated, "
        f"{len(plan.by_kind('delete'))} deleted, "
        f"{len(plan.by_kind('add'))} added.[/]"
    )
    console.print(
        "\n[bold]To preserve your review schedule when importing into Anki:[/]\n"
        "  • File → Import → select the new .apkg\n"
        '  • [bold]Important:[/] uncheck "Merge notetypes" in the import dialog\n'
        "    (Anki may otherwise reject the import if any note's GUID exists\n"
        "    under a different note type in your collection)\n"
        "  • Anki will match notes by GUID and update fields in place\n"
        "  • Cards keep their interval, ease, due date, and review history\n"
        "  • Newly-added cards start fresh; deleted cards' progress is gone\n"
        f"  • Note types are scoped to this deck (e.g. [italic]Basic — {scope}[/]) "
        "to avoid clashing with other note types in your collection"
    )


if __name__ == "__main__":
    app()
