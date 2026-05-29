"""Plan improvements to an existing flashcard deck.

The planner takes the current deck (notes + topic + optional source) and
returns a structured change plan. The CLI applies the plan to produce a new
deck while preserving GUIDs (and therefore review schedules in Anki).

Why batching instead of one big call?
  - Output token budget is the bottleneck. A plan touching 200 cards with
    full field text + reasons easily exceeds the 16k output cap.
  - Smaller batches also make the model's job easier — it can reason about
    one chunk at a time without losing track.

Why batching instead of an agent loop?
  - Agent loops are slow and expensive over hundreds of cards.
  - Improving a card mostly needs LOCAL context (the card itself + nearby
    cards) plus the topic, not iterative reasoning.
  - The user reviews the merged plan as a preview before anything is written,
    so the model doesn't need to be careful about partial commits.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from anthropic import Anthropic

from .apkg_io import ApkgNote
from .render import strip_code_fences

# Cards per planning batch. Sized to keep BOTH the input prompt and the
# expected output well below model limits.
#
# Math: avg note ~250 chars in. A plan op for that note is roughly
# 200-400 chars of JSON (new field text + reason). 50 cards × ~300 = ~15k
# output chars ≈ ~4k output tokens. Comfortably under 16k.
BATCH_SIZE = 50

# Cap on the total deck size we'll plan over. Beyond this we still process
# everything in batches, but we warn the user.
SOFT_TOTAL_CAP = 500

# Source content cap per call. Same source is sent with every batch since
# it's the planner's grounding — we accept that cost for simplicity.
MAX_SOURCE_CHARS = 40_000

# How many cards to sample for the topic-detection call.
TOPIC_SAMPLE_SIZE = 20


@dataclass
class TopicSummary:
    title: str  # short, e.g. "Photosynthesis"
    description: str  # one-sentence description for the planner's context


@dataclass
class CardOp:
    """A single change to apply to the deck."""

    kind: Literal["update", "delete", "add", "retag"]
    guid: Optional[str] = None  # required for update/delete/retag; None for add
    new_fields: Optional[dict[str, str]] = None  # update/add
    new_tags: Optional[list[str]] = None  # update/retag/add
    new_model: Optional[str] = None  # update/add — pick from existing model names
    reason: str = ""


@dataclass
class ChangePlan:
    ops: list[CardOp] = field(default_factory=list)
    deck_name: Optional[str] = None  # if planner suggests a rename
    rationale: str = ""

    def by_kind(self, kind: str) -> list[CardOp]:
        return [op for op in self.ops if op.kind == kind]


# ─── Topic detection ────────────────────────────────────────────────────────


def detect_topic(client: Anthropic, model: str, notes: list[ApkgNote]) -> TopicSummary:
    """Sample cards and ask Claude what the deck is about."""
    if not notes:
        return TopicSummary(title="Empty deck", description="No cards in deck.")

    # Stable random sample so reruns are deterministic-ish.
    rng = random.Random(42)
    sample = rng.sample(notes, k=min(TOPIC_SAMPLE_SIZE, len(notes)))
    sample_text = "\n\n".join(
        _render_note_for_prompt(n, idx=i + 1) for i, n in enumerate(sample)
    )

    msg = client.messages.create(
        model=model,
        max_tokens=512,
        system=(
            "You identify the topic of an Anki flashcard deck from a sample of "
            "its cards. Output JSON only — no prose, no fences."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    "Look at these cards from a deck and tell me what the deck is "
                    "about. Be specific — not 'biology' but 'introductory cellular "
                    "respiration'.\n\n"
                    f"SAMPLE OF {len(sample)} CARD(S) (out of {len(notes)} total):\n\n"
                    f"{sample_text}\n\n"
                    'Return: {"title": "Short title (2-5 words)", '
                    '"description": "One-sentence description of what someone would '
                    'be learning from this deck."}'
                ),
            }
        ],
    )
    raw = "".join(b.text for b in msg.content if b.type == "text")
    parsed = json.loads(strip_code_fences(raw))
    return TopicSummary(
        title=parsed.get("title", "Unknown topic"),
        description=parsed.get("description", ""),
    )


# ─── Change planning ────────────────────────────────────────────────────────


def plan_improvements(
    client: Anthropic,
    model: str,
    notes: list[ApkgNote],
    topic: TopicSummary,
    available_models: list[str],
    grounding_mode: Literal["none", "source", "general_knowledge"],
    source_content: Optional[str] = None,
    user_directive: Optional[str] = None,
    progress_cb=None,
) -> ChangePlan:
    """Ask Claude to produce a change plan for the deck.

    grounding_mode controls how the planner thinks about correctness:
      - "none": improve based on the cards alone (clarity, redundancy, gaps
        between cards). Don't add new factual claims.
      - "source": grounded against `source_content` — verify facts, fill
        gaps the source covers but the deck missed.
      - "general_knowledge": let Claude use its training data as ground
        truth. Riskier — can add hallucinations — but useful when no source.

    `user_directive` is free-form text from the user ("focus on conceptual
    cards, not trivia" or "convert to Dutch"). Optional.

    `progress_cb`, if provided, is called as `cb(batch_idx, total_batches)`
    after each batch completes — lets the CLI show progress for big decks.

    Internally the deck is processed in batches of `BATCH_SIZE` to keep both
    input and output token use safely under model limits. The merged plan
    is what gets returned; deck_name and rationale come from the first
    batch only (later batches see the same topic so a fresh deck name from
    each would just create churn).
    """
    if not notes:
        return ChangePlan()

    total = len(notes)
    batches = [notes[i : i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]

    merged_ops: list[CardOp] = []
    deck_name: Optional[str] = None
    rationales: list[str] = []

    for batch_idx, batch in enumerate(batches):
        plan = _plan_batch(
            client=client,
            model=model,
            batch=batch,
            batch_idx=batch_idx,
            total_batches=len(batches),
            total_notes=total,
            topic=topic,
            available_models=available_models,
            grounding_mode=grounding_mode,
            source_content=source_content,
            user_directive=user_directive,
        )
        merged_ops.extend(plan.ops)
        # Take deck rename only from the first batch; later batches don't
        # get to second-guess. Rationales are concatenated.
        if batch_idx == 0 and plan.deck_name:
            deck_name = plan.deck_name
        if plan.rationale:
            rationales.append(plan.rationale)
        if progress_cb is not None:
            progress_cb(batch_idx + 1, len(batches))

    # De-dupe ops that target the same GUID. The "last write wins" rule is
    # safe here because each GUID only appears in exactly one batch — but
    # the model might return both an `update` and a `retag` for the same
    # card in one batch, in which case keeping both is fine (apply_plan
    # processes them in order).
    return ChangePlan(
        ops=merged_ops,
        deck_name=deck_name,
        rationale=" ".join(rationales)[:1000],  # cap; UI shows it raw
    )


def _plan_batch(
    client: Anthropic,
    model: str,
    batch: list[ApkgNote],
    batch_idx: int,
    total_batches: int,
    total_notes: int,
    topic: TopicSummary,
    available_models: list[str],
    grounding_mode: str,
    source_content: Optional[str],
    user_directive: Optional[str],
) -> ChangePlan:
    """Plan improvements for ONE batch of cards. Internal helper."""
    cards_block = "\n\n".join(
        _render_note_for_prompt(n, idx=i + 1) for i, n in enumerate(batch)
    )

    # Grounding instructions
    if grounding_mode == "source" and source_content:
        grounding_block = (
            "GROUNDING: Use the SOURCE CONTENT below as ground truth. Verify "
            "facts against it. Fix cards that contradict it. Add cards (sparingly) "
            "for important concepts in the source that the deck missed.\n\n"
            f'SOURCE CONTENT:\n"""\n{source_content[:MAX_SOURCE_CHARS]}\n"""\n'
        )
    elif grounding_mode == "general_knowledge":
        grounding_block = (
            "GROUNDING: Use your general knowledge to verify and improve cards. "
            "Be conservative — only flag a card as factually wrong if you are "
            "highly confident. For uncertain cases, prefer clarity improvements "
            "over factual rewrites.\n"
        )
    else:
        grounding_block = (
            "GROUNDING: No external source. Improve cards based on the cards "
            "themselves — fix ambiguous wording, remove duplicates, merge "
            "fragmented cards, split overloaded ones. Do NOT add new factual "
            "claims you can't support from the existing cards.\n"
        )

    directive_block = ""
    if user_directive:
        directive_block = (
            f"\nUSER DIRECTIVE (override defaults if it conflicts):\n{user_directive}\n"
        )

    models_block = ", ".join(f'"{m}"' for m in available_models)

    batch_context = ""
    if total_batches > 1:
        batch_context = (
            f"\nBATCH {batch_idx + 1} OF {total_batches}: This is batch "
            f"{batch_idx + 1} of {total_batches} for a deck of {total_notes} "
            "cards. Return ops for THIS batch's cards only. The other batches "
            "are handled separately.\n"
        )

    system = (
        "You improve Anki flashcard decks. Your output is a JSON change plan "
        "that another program will apply. Output JSON only — no commentary, "
        "no code fences.\n\n"
        "PRESERVE LEARNING PROGRESS:\n"
        "- Every card has a `guid`. Cards retained from the deck MUST keep "
        "their original guid in your `update` ops.\n"
        "- Use `update` for in-place edits — this preserves the user's review "
        "schedule on that card.\n"
        "- Use `delete` only when a card is genuinely useless (true duplicate, "
        "trivia not worth knowing, factually wrong with no easy fix). Each "
        "delete loses the user's progress on that card.\n"
        "- Use `add` to fill gaps. Added cards are net-new and will start with "
        "no review history. Be conservative — don't pad the deck.\n"
        "- Use `retag` for tag-only changes (cheaper than full update).\n\n"
        "MODEL TYPE CONSTRAINT — VERY IMPORTANT:\n"
        "- A card's note type is either 'cloze' or 'basic'. You may NEVER "
        "convert between the two. Anki will refuse to import a deck where "
        "the same note's GUID appears under one type in the user's existing "
        "collection but the opposite type in the new package.\n"
        "- If you genuinely need to change a card's type (rare!), do it as "
        "a `delete` of the original PLUS an `add` of a replacement. The "
        "replacement gets a fresh GUID and Anki imports it cleanly. The "
        "user loses scheduling on that one card — explain in the `reason`.\n"
        "- For `update` ops, you MAY set `new_model` only to switch between "
        "models OF THE SAME TYPE (e.g. Basic → Basic+Reverse). Never across "
        "types.\n\n"
        "QUALITY HEURISTICS for a good Anki card:\n"
        "- The cue is unambiguous — exactly one good answer comes to mind.\n"
        "- The answer is short and specific. Lists with 2-3 items max.\n"
        "- One concept per card. If a card asks two things, split it.\n"
        "- For cloze deletions, the deletion targets the key fact, not "
        "filler words.\n"
        '- "What is X?" cards should usually be flipped to test recall both ways '
        "(unless the model used is already a basic_reverse).\n\n"
        "OUTPUT BREVITY: keep `reason` fields short (one sentence). Only "
        "include `new_fields` keys you actually want overwritten. Skip cards "
        "that need no change — don't emit pointless ops."
    )

    user_msg = (
        f"DECK TOPIC: {topic.title}\n"
        f"DECK DESCRIPTION: {topic.description}\n\n"
        f"AVAILABLE NOTE MODELS: {models_block}\n"
        f"{grounding_block}"
        f"{directive_block}"
        f"{batch_context}"
        f"\nCARDS TO REVIEW ({len(batch)} card(s)):\n\n{cards_block}\n\n"
        "Produce a change plan. Schema:\n"
        "{\n"
        '  "deck_name": "optional new deck name (only emit in batch 1; omit otherwise)",\n'
        '  "rationale": "1-2 sentences summarizing this batch\'s changes",\n'
        '  "ops": [\n'
        '    {"kind":"update", "guid":"...", "new_fields":{"Front":"...","Back":"..."},'
        ' "new_tags":["..."], "new_model":"Basic", "reason":"..."},\n'
        '    {"kind":"delete", "guid":"...", "reason":"true duplicate of guid X"},\n'
        '    {"kind":"add", "new_fields":{"Front":"...","Back":"..."},'
        ' "new_tags":["..."], "new_model":"Basic", "reason":"gap on photoperiod"},\n'
        '    {"kind":"retag", "guid":"...", "new_tags":["topic::photosynthesis"], "reason":"..."}\n'
        "  ]\n"
        "}\n\n"
        "Field names in `new_fields` MUST match the model — Basic uses "
        "{Front, Back}, Cloze uses {Text, Back Extra}, etc. If you change "
        "`new_model`, use the new model's field names."
    )

    msg = client.messages.create(
        model=model,
        max_tokens=16384,  # raised from 8192 — output cap is the bottleneck
        system=system,
        messages=[{"role": "user", "content": user_msg}],
    )

    raw = "".join(b.text for b in msg.content if b.type == "text")
    parsed = _parse_plan_json(raw, batch_idx=batch_idx)

    ops = []
    for op_dict in parsed.get("ops", []):
        kind = op_dict.get("kind")
        if kind not in ("update", "delete", "add", "retag"):
            continue
        ops.append(
            CardOp(
                kind=kind,
                guid=op_dict.get("guid"),
                new_fields=op_dict.get("new_fields"),
                new_tags=op_dict.get("new_tags"),
                new_model=op_dict.get("new_model"),
                reason=op_dict.get("reason", ""),
            )
        )

    return ChangePlan(
        ops=ops,
        deck_name=parsed.get("deck_name"),
        rationale=parsed.get("rationale", ""),
    )


def _parse_plan_json(raw: str, batch_idx: int) -> dict:
    """Parse the planner's JSON output, salvaging truncated responses.

    If the response was cut off mid-string (model hit max_tokens), normal
    json.loads raises. We try to recover by trimming back to the last
    complete `}` inside `"ops": [...]` and then completing the surrounding
    structure. Better to lose a few ops than the whole batch.
    """
    text = strip_code_fences(raw).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Salvage path: find the last complete op object inside ops[].
    # Pattern: ops": [ ... ,? <last complete {}> , (truncated junk)
    # Strategy: walk the string with a brace counter starting at the first
    # `[` after `"ops"` and remember the index of every `}` that closes a
    # depth-1 object (i.e. a complete op).
    ops_start = re.search(r'"ops"\s*:\s*\[', text)
    if not ops_start:
        # Couldn't even locate the ops array — give up.
        import sys

        print(
            f"[warning] Batch {batch_idx + 1}: plan response wasn't valid JSON "
            "and no `ops` array found. Skipping batch.",
            file=sys.stderr,
        )
        return {"ops": []}

    arr_start = ops_start.end() - 1  # index of the `[`
    last_complete_op_end = -1
    depth = 0
    in_string = False
    escape = False
    obj_depth = 0  # nesting depth of '{' inside the array

    for i in range(arr_start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\" and in_string:
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                # Whole array closed cleanly — but parent JSON failed.
                # Reconstruct around what we have.
                break
        elif c == "{":
            obj_depth += 1
        elif c == "}":
            obj_depth -= 1
            if obj_depth == 0 and depth == 1:
                last_complete_op_end = i

    if last_complete_op_end < 0:
        import sys

        print(
            f"[warning] Batch {batch_idx + 1}: plan response was truncated "
            "before any complete op. Skipping batch.",
            file=sys.stderr,
        )
        return {"ops": []}

    # Reconstruct: [...up to and including the last complete `}` ...] }
    salvaged = text[: last_complete_op_end + 1] + "]}"
    try:
        result = json.loads(salvaged)
        import sys

        print(
            f"[warning] Batch {batch_idx + 1}: plan response was truncated; "
            f"salvaged {len(result.get('ops', []))} complete op(s).",
            file=sys.stderr,
        )
        return result
    except json.JSONDecodeError as exc:
        import sys

        print(
            f"[warning] Batch {batch_idx + 1}: salvage attempt failed ({exc}). "
            "Skipping batch.",
            file=sys.stderr,
        )
        return {"ops": []}


# ─── Helpers ────────────────────────────────────────────────────────────────


def _render_note_for_prompt(note: ApkgNote, idx: int) -> str:
    """Format a note for inclusion in the prompt. Includes GUID + tags."""
    lines = [
        f"--- Card {idx} ---",
        f"guid: {note.guid}",
        f"model: {note.model_name}",
    ]
    for fname, fval in note.fields.items():
        # Truncate very long field values to keep the prompt manageable.
        v = fval if len(fval) <= 600 else fval[:600] + " …[truncated]"
        lines.append(f"  {fname}: {v}")
    if note.tags:
        lines.append(f"tags: {', '.join(note.tags)}")
    return "\n".join(lines)


def apply_plan(notes: list[ApkgNote], plan: ChangePlan) -> list[ApkgNote]:
    """Apply a plan to a list of notes, returning the new list.

    Updates and retags are applied in place (with a copy). Deletes filter
    notes out. Adds get fresh GUIDs (genanki will generate them at write
    time — we use a sentinel here that write_apkg recognizes).

    Defensive enforcement: cross-type model changes (basic↔cloze) are
    converted into delete+add automatically. Anki refuses to import packages
    where a GUID appears under one note type in the user's collection but
    the opposite type in the new package — so type-flipping updates would
    cause "Cloze notetypes cannot be merged with regular notetypes" errors.
    The original card is deleted (loses its schedule), a replacement is
    added (starts fresh).
    """
    by_guid: dict[str, ApkgNote] = {n.guid: n for n in notes}

    # First pass: split type-flipping updates into delete + add.
    # A type flip is detected by comparing model_name keywords ("cloze" vs not).
    safe_ops: list[CardOp] = []
    forced_deletes: list[str] = []  # guids of cards whose update became a delete
    forced_adds: list[CardOp] = []
    for op in plan.ops:
        if op.kind == "update" and op.new_model and op.guid and op.guid in by_guid:
            original_is_cloze = "cloze" in by_guid[op.guid].model_name.lower()
            new_is_cloze = "cloze" in op.new_model.lower()
            if original_is_cloze != new_is_cloze:
                # Type flip — split into delete + add.
                forced_deletes.append(op.guid)
                forced_adds.append(
                    CardOp(
                        kind="add",
                        new_model=op.new_model,
                        new_fields=op.new_fields,
                        new_tags=op.new_tags,
                        reason=f"converted from {by_guid[op.guid].model_name} (orig guid {op.guid[:12]}…); "
                        f"{op.reason}".strip("; "),
                    )
                )
                continue
        safe_ops.append(op)

    # Combine: original deletes + forced deletes from type-flip protection.
    deleted_guids = {op.guid for op in safe_ops if op.kind == "delete" and op.guid}
    deleted_guids.update(forced_deletes)

    # Updates
    for op in safe_ops:
        if op.kind != "update":
            continue
        if op.guid is None or op.guid not in by_guid or op.guid in deleted_guids:
            continue
        n = by_guid[op.guid]
        new_fields = dict(n.fields)
        if op.new_model and op.new_model != n.model_name:
            # Same-type model change: fields are reset to whatever
            # new_fields specifies (the new model has different field names).
            new_fields = dict(op.new_fields or {})
            n = ApkgNote(
                guid=n.guid,
                model_name=op.new_model,
                fields=new_fields,
                tags=op.new_tags if op.new_tags is not None else n.tags,
                deck_name=n.deck_name,
            )
        else:
            if op.new_fields:
                new_fields.update(op.new_fields)
            n = ApkgNote(
                guid=n.guid,
                model_name=n.model_name,
                fields=new_fields,
                tags=op.new_tags if op.new_tags is not None else n.tags,
                deck_name=n.deck_name,
            )
        by_guid[op.guid] = n

    # Retags (cheaper, but treat same as update with only tags set)
    for op in safe_ops:
        if op.kind != "retag":
            continue
        if op.guid is None or op.guid not in by_guid or op.guid in deleted_guids:
            continue
        n = by_guid[op.guid]
        if op.new_tags is not None:
            by_guid[op.guid] = ApkgNote(
                guid=n.guid,
                model_name=n.model_name,
                fields=n.fields,
                tags=op.new_tags,
                deck_name=n.deck_name,
            )

    # Now drop deleted notes
    surviving = [n for guid, n in by_guid.items() if guid not in deleted_guids]

    # Adds: append with sentinel GUID. write_apkg will replace these with
    # fresh genanki-generated GUIDs.
    for op in safe_ops + forced_adds:
        if op.kind != "add":
            continue
        if not op.new_fields or not op.new_model:
            continue
        surviving.append(
            ApkgNote(
                guid="",  # sentinel: empty string → write_apkg generates one
                model_name=op.new_model,
                fields=op.new_fields,
                tags=op.new_tags or [],
                deck_name=notes[0].deck_name if notes else "Improved",
            )
        )

    return surviving
