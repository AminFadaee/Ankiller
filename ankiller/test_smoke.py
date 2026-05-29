"""Tests we can run without hitting the network or the Anthropic API."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ─── safe_filename ──────────────────────────────────────────────────────────
from ankiller.obsidian import safe_filename, write_note


def test_safe_filename():
    assert safe_filename("Bronze layer") == "Bronze layer"
    assert safe_filename("AI/ML") == "AI-ML"
    assert safe_filename("path\\with:bad*chars?") == "path-with-bad-chars"
    assert safe_filename("  multiple   spaces  ") == "multiple spaces"
    assert safe_filename("") == "Untitled"
    assert safe_filename("...") == "Untitled"  # all stripped → fallback
    assert safe_filename(".hidden") == "hidden"  # leading dots stripped
    # Round-trip: filename must equal wikilink-target
    for term in ["Foo", "AI/ML", "C++", "x86_64"]:
        assert safe_filename(term) == safe_filename(safe_filename(term))
    print("✓ safe_filename")


# ─── write_note ─────────────────────────────────────────────────────────────
def test_write_note_basic():
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp)
        path, written = write_note(
            vault,
            "Bronze layer",
            body="Some content here.",
            frontmatter={"source": "https://x.test", "date": "2026-04-26"},
        )
        assert path == vault / "Bronze layer.md"
        assert written is True
        text = path.read_text()
        assert text.startswith("---\n")
        assert "source: https://x.test" not in text  # has colon → must be quoted
        assert 'source: "https://x.test"' in text
        assert "date: 2026-04-26" in text
        assert "# Bronze layer" in text
        assert "Some content here." in text
        print("✓ write_note basic")


def test_write_note_no_overwrite():
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp)
        write_note(vault, "Bronze", body="first")
        path, written = write_note(vault, "Bronze", body="second", overwrite=False)
        assert written is False
        assert "first" in path.read_text()
        assert "second" not in path.read_text()
        # With overwrite=True it does change
        path, written = write_note(vault, "Bronze", body="third", overwrite=True)
        assert written is True
        assert "third" in path.read_text()
        print("✓ write_note overwrite semantics")


def test_write_note_filename_sanitized():
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp)
        path, _ = write_note(vault, "AI/ML", body="x")
        assert path.name == "AI-ML.md"
        print("✓ write_note sanitizes filename")


# ─── strip_code_fences ──────────────────────────────────────────────────────
from ankiller.render import md_to_html, strip_code_fences


def test_strip_code_fences():
    assert strip_code_fences('{"a": 1}') == '{"a": 1}'
    assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences("```markdown\n# h\n```") == "# h"
    print("✓ strip_code_fences")


def test_md_to_html():
    # Cloze markers must pass through (they aren't markdown)
    out = md_to_html("This is {{c1::important}}")
    assert "{{c1::important}}" in out
    # Bold/italic render
    assert "<strong>bold</strong>" in md_to_html("**bold**")
    assert "<em>x</em>" in md_to_html("*x*")
    # Empty input → empty output
    assert md_to_html("") == ""
    print("✓ md_to_html (incl. cloze passthrough)")


# ─── agent loop with mocked client ──────────────────────────────────────────
from ankiller.agent import (
    READ_EXCERPT_TOOL,
    Done,
    make_read_excerpt_handler,
    run_agent_loop,
)


def test_agent_loop_with_mock():
    """Two-turn mock: model calls read_excerpt, then save_result with a value."""
    SAVE_TOOL = {
        "name": "save_result",
        "description": "save",
        "input_schema": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    }

    # Turn 1: model calls read_excerpt
    turn1 = MagicMock()
    turn1.stop_reason = "tool_use"
    tu1 = MagicMock()
    tu1.type = "tool_use"
    tu1.name = "read_excerpt"
    tu1.id = "t1"
    tu1.input = {"start": 0, "end": 10}
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = "thinking..."
    turn1.content = [text_block, tu1]

    # Turn 2: model calls save_result with the answer
    turn2 = MagicMock()
    turn2.stop_reason = "tool_use"
    tu2 = MagicMock()
    tu2.type = "tool_use"
    tu2.name = "save_result"
    tu2.id = "t2"
    tu2.input = {"value": "the answer is 42"}
    turn2.content = [tu2]

    client = MagicMock()
    client.messages.create.side_effect = [turn1, turn2]

    seen_text = []
    result = run_agent_loop(
        client=client,
        model="m",
        system="sys",
        user_message="do it",
        tools=[READ_EXCERPT_TOOL, SAVE_TOOL],
        handlers={
            "read_excerpt": make_read_excerpt_handler("0123456789ABCDEF"),
            "save_result": lambda inp: Done(value=inp["value"], ack="ok"),
        },
        on_text=seen_text.append,
        max_turns=5,
    )
    assert result == "the answer is 42"
    assert seen_text == ["thinking..."]
    assert client.messages.create.call_count == 2
    print("✓ agent loop with mock (Done sentinel + read_excerpt round-trip)")


def test_agent_loop_unknown_tool():
    """Loop returns an is_error tool_result for an unknown tool, then recovers."""
    import copy

    turn1 = MagicMock()
    turn1.stop_reason = "tool_use"
    tu1 = MagicMock()
    tu1.type = "tool_use"
    tu1.name = "nope"
    tu1.id = "t1"
    tu1.input = {}
    turn1.content = [tu1]

    turn2 = MagicMock()
    turn2.stop_reason = "tool_use"
    tu2 = MagicMock()
    tu2.type = "tool_use"
    tu2.name = "save"
    tu2.id = "t2"
    tu2.input = {"v": 1}
    turn2.content = [tu2]

    # Snapshot messages at each call (call_args_list holds live refs to a
    # mutating list, so we deep-copy on the way through).
    snapshots = []
    responses = iter([turn1, turn2])

    def side_effect(**kwargs):
        snapshots.append(copy.deepcopy(kwargs.get("messages", [])))
        return next(responses)

    client = MagicMock()
    client.messages.create.side_effect = side_effect
    SAVE = {
        "name": "save",
        "description": "x",
        "input_schema": {
            "type": "object",
            "properties": {"v": {"type": "integer"}},
            "required": ["v"],
        },
    }

    out = run_agent_loop(
        client=client,
        model="m",
        system="s",
        user_message="u",
        tools=[SAVE],
        handlers={"save": lambda i: Done(value=i["v"])},
        max_turns=5,
    )
    assert out == 1
    # On call 2, the last user message should contain the is_error tool_result
    # from turn 1's unknown-tool call.
    last_user_msg = snapshots[1][-1]
    error_results = [r for r in last_user_msg["content"] if r.get("is_error")]
    assert len(error_results) == 1
    assert "Unknown tool: nope" in error_results[0]["content"]
    print("✓ agent loop handles unknown tool gracefully")


# ─── Concept extraction parsing (no API call, just JSON parsing) ────────────
from ankiller.concepts import Concept, extract_concepts, fill_concept_notes


def test_extract_concepts_with_mock():
    """Verify result parsing + defensive sort by importance desc."""
    msg = MagicMock()
    block = MagicMock()
    block.type = "text"
    block.text = (
        '{"concepts": ['
        '{"term": "Bronze", "importance": 7, "external_url": null, "one_line": "raw"},'
        '{"term": "Gold", "importance": 9, "external_url": "https://x", "one_line": "best"},'
        '{"term": "Silver", "importance": 8, "external_url": null, "one_line": "mid"}'
        "]}"
    )
    msg.content = [block]
    client = MagicMock()
    client.messages.create.return_value = msg

    result = extract_concepts(client, "m", "irrelevant content")
    assert [c.term for c in result] == ["Gold", "Silver", "Bronze"]  # sorted desc
    assert result[0].external_url == "https://x"
    assert result[1].external_url is None
    assert all(isinstance(c, Concept) for c in result)
    print("✓ extract_concepts parses + sorts")


def test_fill_concept_notes_empty():
    """Empty input → empty output, no API call."""
    client = MagicMock()
    out = fill_concept_notes(client, "m", "src", "https://u", [])
    assert out == {}
    client.messages.create.assert_not_called()
    print("✓ fill_concept_notes short-circuits on empty input")


# ─── Summarize: linking instruction generation (pure-function smoke) ────────
import summarize


def test_summary_levels_have_required_keys():
    for k, v in summarize.SUMMARY_LEVELS.items():
        assert "label" in v, f"{k} missing label"
        assert "guidance" in v, f"{k} missing guidance"
    assert set(summarize.SUMMARY_LEVELS) == {
        "verbatim",
        "detailed",
        "standard",
        "brief",
        "tldr",
    }
    print("✓ SUMMARY_LEVELS structure")


def test_generate_summary_builds_correct_prompt():
    """Capture the user prompt and verify the linking + image blocks make sense."""
    captured = {}
    fake_resp = MagicMock()
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = "---\nsource: u\n---\n# T\nBody."
    fake_resp.content = [text_block]
    client = MagicMock()

    def capture(**kwargs):
        captured.update(kwargs)
        return fake_resp

    client.messages.create.side_effect = capture

    out = summarize.generate_summary(
        client=client,
        model="m",
        source_url="https://example.com",
        source_title="T",
        source_content="some content " * 50,
        selected_topics=[{"name": "Topic A", "summary": "intro"}],
        level="standard",
        image_attachments=[Path("/tmp/img-00.png"), Path("/tmp/img-01.png")],
        concept_choices={
            "Bronze layer": {"action": "from_source"},
            "Medallion architecture": {
                "action": "external",
                "url": "https://databricks.com/glossary/medallion",
            },
            "Skipped term": {"action": "skip"},  # should NOT appear
        },
        extras={"output_language": "Dutch"},
    )
    assert out.startswith("---")
    user_msg = captured["messages"][0]["content"]
    # Linking block
    assert (
        "[Medallion architecture](https://databricks.com/glossary/medallion)"
        in user_msg
    )
    assert "[[Bronze layer]]" in user_msg
    assert "Skipped term" not in user_msg
    # Image block
    assert "attachments/img-00.png" in user_msg
    # Topics block
    assert "Topic A: intro" in user_msg
    # Extras block
    assert "output_language: Dutch" in user_msg
    # Level guidance block (substring of standard guidance)
    assert "main ideas" in user_msg
    print("✓ generate_summary builds correct prompt")


def test_generate_summary_strips_code_fences():
    fake_resp = MagicMock()
    block = MagicMock()
    block.type = "text"
    block.text = "```markdown\n---\nsource: u\n---\n# T\nBody.\n```"
    fake_resp.content = [block]
    client = MagicMock()
    client.messages.create.return_value = fake_resp
    out = summarize.generate_summary(
        client=client,
        model="m",
        source_url="u",
        source_title="T",
        source_content="x",
        selected_topics=[],
        level="tldr",
        image_attachments=[],
        concept_choices={},
        extras={},
    )
    assert "```" not in out
    assert out.startswith("---")
    print("✓ generate_summary strips trailing code fences")


# ─── End-to-end deck build (regression: refactor doesn't break flashcards) ──
import flashcards


def test_deck_build_e2e():
    """Build a deck with mock cards, crack open the .apkg, verify HTML rendering."""
    import json as jsonlib
    import sqlite3
    import zipfile

    cards = [
        {"type": "basic", "topic": "T", "front": "**bold q**", "back": "answer"},
        {"type": "cloze", "topic": "T", "text": "Capital is {{c1::Paris}}"},
        {"type": "basic_reverse", "topic": "T", "front": "term", "back": "*def*"},
        # malformed cloze should coerce to basic
        {"type": "cloze", "topic": "T", "text": "no markers here"},
    ]
    models = flashcards.load_models(flashcards.DEFAULT_TEMPLATES_DIR)
    with tempfile.TemporaryDirectory() as tmp:
        deck, media = flashcards.build_deck("Test", cards, [], None, models)
        import genanki

        out = Path(tmp) / "test.apkg"
        genanki.Package(deck).write_to_file(str(out))
        assert out.exists() and out.stat().st_size > 1000

        # Crack open and verify markdown was rendered to HTML
        with zipfile.ZipFile(out) as zf:
            db_path = Path(tmp) / "collection.anki2"
            with zf.open("collection.anki2") as zfile:
                db_path.write_bytes(zfile.read())
        conn = sqlite3.connect(db_path)
        notes = conn.execute("SELECT flds FROM notes").fetchall()
        conn.close()
        # First card (basic): front should be HTML <strong>bold q</strong>
        flds_first = notes[0][0]
        assert "<strong>bold q</strong>" in flds_first
        # Cloze card: cloze marker preserved verbatim
        flds_cloze = notes[1][0]
        assert "{{c1::Paris}}" in flds_cloze
    print("✓ deck builds end-to-end, markdown→HTML rendering preserved")


if __name__ == "__main__":
    test_safe_filename()
    test_write_note_basic()
    test_write_note_no_overwrite()
    test_write_note_filename_sanitized()
    test_strip_code_fences()
    test_md_to_html()
    test_agent_loop_with_mock()
    test_agent_loop_unknown_tool()
    test_extract_concepts_with_mock()
    test_fill_concept_notes_empty()
    test_summary_levels_have_required_keys()
    test_generate_summary_builds_correct_prompt()
    test_generate_summary_strips_code_fences()
    test_deck_build_e2e()
    print("\nALL TESTS PASSED")
