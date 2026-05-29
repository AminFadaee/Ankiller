"""Read and write Anki .apkg files at the level of notes (GUIDs, fields, tags).

The big constraint: when re-importing into Anki, the schedule on each card is
preserved iff the note GUID matches an existing one. So `read_apkg` returns
GUIDs as opaque strings, and `write_apkg` reuses them on every note that came
from the input. New notes added during improvement get fresh genanki-style
GUIDs, which Anki treats as net-new.

We deliberately don't read or copy the `cards` or `revlog` tables — the
schedule lives in the user's Anki collection, not in the .apkg. Re-importing
with matching GUIDs preserves it automatically.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# In Anki, fields are joined with the unit-separator character (\x1f).
FIELD_SEP = "\x1f"


@dataclass
class ApkgNote:
    """One note read from an Anki package."""

    guid: str
    model_name: str  # e.g. "Basic", "Cloze", "AnkillerBasic"
    fields: dict[str, str]  # {field_name: value}
    tags: list[str]
    deck_name: str  # default deck if no original deck info


@dataclass
class ApkgModel:
    """A note model (note type) definition extracted from the package."""

    name: str
    field_names: list[str]
    is_cloze: bool


@dataclass
class ApkgDeck:
    """A complete deck loaded from an .apkg file."""

    name: str
    notes: list[ApkgNote] = field(default_factory=list)
    models: dict[str, ApkgModel] = field(default_factory=dict)  # by name
    description: str = ""  # deck-level description, if any (often the source URL)


def read_apkg(path: Path) -> ApkgDeck:
    """Read a .apkg into a normalized ApkgDeck.

    Anki packages are zip archives containing one or more SQLite databases
    plus media files. Modern Anki exports (Anki 23.10+) contain THREE
    candidate databases:

      collection.anki21b  — zstd-compressed, current format (preferred)
      collection.anki21   — uncompressed v18 format
      collection.anki2    — legacy placeholder containing only a "please
                            update Anki" note, present so old Anki versions
                            don't silently misimport the package.

    We must try them in priority order — reading anki2 first will give you
    the placeholder note instead of the real deck, which is a confusing
    failure mode (user sees a topic like "Anki Update Error Message").

    We only read notes + models, not cards or revlog — those live in the
    user's collection on import.
    """
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Package not found: {path}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(path) as zf:
            zf.extractall(tmp_path)

        db_path = _select_collection_db(tmp_path)

        conn = sqlite3.connect(db_path)
        try:
            return _parse_collection_db(conn, source_apkg=path)
        finally:
            conn.close()


def _select_collection_db(extracted_dir: Path) -> Path:
    """Pick the best collection database, decompressing zstd if needed.

    Priority: anki21b > anki21 > anki2. If anki21b exists but zstandard isn't
    installed, fall back to anki21 (or anki2 if that's all we have) with a
    warning logged via stderr — the user will see it.
    """
    anki21b = extracted_dir / "collection.anki21b"
    anki21 = extracted_dir / "collection.anki21"
    anki2 = extracted_dir / "collection.anki2"

    if anki21b.exists():
        # Try to decompress. Anki uses zstd with no special framing.
        decompressed = extracted_dir / "collection.anki21b.decoded"
        try:
            import zstandard  # optional dep

            with anki21b.open("rb") as f, decompressed.open("wb") as out:
                dctx = zstandard.ZstdDecompressor()
                dctx.copy_stream(f, out)
            return decompressed
        except ImportError:
            # zstandard not installed — fall through to lower-priority formats.
            import sys

            print(
                "[warning] This .apkg uses the new collection.anki21b format "
                "(zstd-compressed). Install `zstandard` for best fidelity:\n"
                "    pip install zstandard\n"
                "Falling back to an older embedded format.",
                file=sys.stderr,
            )
        except Exception as exc:
            import sys

            print(
                f"[warning] Failed to decompress collection.anki21b: {exc}. "
                f"Falling back to older format.",
                file=sys.stderr,
            )

    if anki21.exists():
        return anki21
    if anki2.exists():
        return anki2
    raise ValueError(
        "No collection database found in .apkg. Looked for: "
        "collection.anki21b, collection.anki21, collection.anki2."
    )


# Heuristic: the legacy placeholder note in anki2 has fields containing one
# of these phrases. We check for them after parsing — if we got to anki2 as
# our chosen DB and it matches this pattern, we know we're looking at the
# placeholder, not real data.
_PLACEHOLDER_PHRASES = (
    "please update to the latest version of anki",
    "update anki to the latest version",
    "newer version of anki",
    "this deck requires a newer version",
)


def _looks_like_anki_update_placeholder(notes: list[ApkgNote]) -> bool:
    """True if this collection is the legacy 'please update Anki' stub."""
    if len(notes) != 1:
        return False
    n = notes[0]
    blob = " ".join(n.fields.values()).lower()
    return any(phrase in blob for phrase in _PLACEHOLDER_PHRASES)


def _parse_collection_db(conn: sqlite3.Connection, source_apkg: Path) -> ApkgDeck:
    """Parse an open SQLite connection into an ApkgDeck."""
    row = conn.execute("SELECT models, decks FROM col LIMIT 1").fetchone()
    if not row:
        raise ValueError("Empty col table")
    models_json, decks_json = row
    models_raw = json.loads(models_json)
    decks_raw = json.loads(decks_json)

    # Build model name + field-list lookup keyed by model id.
    # Cloze detection: model.type == 1 in Anki's schema means cloze.
    models_by_id: dict[int, ApkgModel] = {}
    for mid_str, m in models_raw.items():
        mid = int(mid_str)
        models_by_id[mid] = ApkgModel(
            name=m["name"],
            field_names=[f["name"] for f in m.get("flds", [])],
            is_cloze=(m.get("type", 0) == 1),
        )

    # Pick a "primary" deck name. There's usually one user deck plus
    # the built-in "Default". Prefer the non-default if there's a tie.
    deck_name = "Imported"
    description = ""
    chosen_deck = None
    for did_str, d in decks_raw.items():
        if d.get("name") in ("Default", "default"):
            continue
        if chosen_deck is None or len(d.get("name", "")) > len(
            chosen_deck.get("name", "")
        ):
            chosen_deck = d
    if chosen_deck:
        deck_name = chosen_deck.get("name", deck_name)
        description = chosen_deck.get("desc", "") or ""

    # Read notes. flds is the \x1f-joined field string; we split it
    # against the model's field list to get a {name: value} dict.
    note_rows = conn.execute(
        "SELECT id, guid, mid, flds, tags FROM notes ORDER BY id"
    ).fetchall()

    notes: list[ApkgNote] = []
    for nid, guid, mid, flds, tags_str in note_rows:
        model = models_by_id.get(mid)
        if not model:
            # Unknown model — keep raw fields under generic names so
            # we don't lose data, but skip fancy formatting.
            raw_values = (flds or "").split(FIELD_SEP)
            fields_dict = {f"Field{i+1}": v for i, v in enumerate(raw_values)}
            model_name = f"UnknownModel-{mid}"
        else:
            raw_values = (flds or "").split(FIELD_SEP)
            # Pad/truncate to match the model's field list exactly.
            if len(raw_values) < len(model.field_names):
                raw_values = raw_values + [""] * (
                    len(model.field_names) - len(raw_values)
                )
            elif len(raw_values) > len(model.field_names):
                raw_values = raw_values[: len(model.field_names)]
            fields_dict = dict(zip(model.field_names, raw_values))
            model_name = model.name

        # Tags column is space-separated, with leading + trailing spaces.
        tags = [t for t in (tags_str or "").strip().split() if t]

        notes.append(
            ApkgNote(
                guid=guid,
                model_name=model_name,
                fields=fields_dict,
                tags=tags,
                deck_name=deck_name,
            )
        )

    # Catch the "Anki update placeholder" failure mode: legacy collection.anki2
    # in modern packages is just a stub note telling old Anki to upgrade. If
    # we ended up reading that, the real data is in anki21b — and we couldn't
    # get to it. Tell the user clearly.
    if _looks_like_anki_update_placeholder(notes):
        raise ValueError(
            f"The .apkg at {source_apkg.name} contains only the legacy "
            "'please update Anki' placeholder. The real deck is in "
            "collection.anki21b (zstd-compressed), which requires the "
            "`zstandard` Python package to read.\n"
            "Fix:  pip install zstandard"
        )

    return ApkgDeck(
        name=deck_name,
        notes=notes,
        models={m.name: m for m in models_by_id.values()},
        description=description,
    )


# ─── Writing ────────────────────────────────────────────────────────────────


def write_apkg(
    output_path: Path,
    deck_name: str,
    notes: list[ApkgNote],
    genanki_models: dict[str, "genanki.Model"],  # type: ignore  # forward ref
    description: str = "",
) -> Path:
    """Write a list of ApkgNotes back out as a .apkg file.

    GUID handling:
      - Notes with a non-empty `guid` keep that GUID (preserves Anki schedule
        on re-import).
      - Notes with empty/missing `guid` get one generated by genanki — these
        appear as net-new on import.

    `genanki_models` maps a model name → a genanki.Model object. Every note's
    `model_name` MUST be a key in this dict; the caller is responsible for
    resolving any aliases beforehand (see `resolve_model_name`).
    """
    import genanki  # local import — improve.py imports apkg_io but flashcards has genanki

    deck_id = abs(hash(deck_name)) % (10**10) or 1
    deck = genanki.Deck(deck_id, deck_name, description=description)

    media_files: list[str] = []  # we don't carry media through improvements yet
    for n in notes:
        model = genanki_models.get(n.model_name)
        if model is None:
            raise ValueError(
                f"No genanki Model registered for note model '{n.model_name}'. "
                f"Available: {list(genanki_models.keys())}"
            )
        # Field order must match the model's field declarations exactly.
        # Pull values in the model's declared order; missing keys → empty string.
        field_values = [n.fields.get(f["name"], "") for f in model.fields]
        kwargs = {"model": model, "fields": field_values, "tags": n.tags}
        if n.guid:
            kwargs["guid"] = n.guid
        deck.add_note(genanki.Note(**kwargs))

    pkg = genanki.Package(deck)
    pkg.media_files = media_files
    output_path = Path(output_path)
    pkg.write_to_file(str(output_path))
    return output_path


def resolve_model_name(deck_model_name: str, available: list[str]) -> Optional[str]:
    """Match a deck's model name against locally available models.

    Anki note types vary widely across decks ("Basic", "Basic+Reverse",
    "Cloze (Stephen Mahood)", "Basic (and reversed card)" etc). We map the
    deck's name to one of our local templates by simple keyword detection.
    Returns None if no match — caller decides whether to error or skip.
    """
    name_lower = deck_model_name.lower()
    is_cloze = "cloze" in name_lower
    is_reverse = "reverse" in name_lower or "reversed" in name_lower

    # Try to find a local model with matching shape. Keyword priority order
    # matters: cloze before basic_reverse before basic, since "Cloze (Basic
    # variant)" should match cloze, not basic.
    candidates_in_priority = []
    for cand in available:
        cand_lower = cand.lower()
        if is_cloze and "cloze" in cand_lower:
            return cand
        if is_reverse and ("reverse" in cand_lower or "reversed" in cand_lower):
            candidates_in_priority.append(cand)
        elif (
            not is_cloze
            and not is_reverse
            and "basic" in cand_lower
            and "reverse" not in cand_lower
        ):
            candidates_in_priority.append(cand)
    if candidates_in_priority:
        return candidates_in_priority[0]
    return None
