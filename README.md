# flashcards & summarize

Two tools that turn a webpage into something you can actually study from:

- **`flashcards.py`** — generate an Anki deck (`.apkg`) from a URL, agent-style.
- **`summarize.py`** — generate an Obsidian markdown note from a URL, with per-concept linking and **merge-into-existing-vault-notes** support.

Both are interactive (`questionary`-driven), both share their building blocks via the `ankiller/` package.

## Install

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit and paste your key + vault path
```

`.env` keys:

- `ANTHROPIC_API_KEY` — required for both scripts. Override at runtime with `--api-key`.
- `VAULT` — required for `summarize.py`. Path to your Obsidian vault.

## flashcards.py

```bash
python flashcards.py https://en.wikipedia.org/wiki/Photosynthesis
python flashcards.py https://example.com/article -o biology.apkg --name "Bio chapter 3"
python flashcards.py https://example.com --model claude-opus-4-7
```

Scrapes the article, asks Claude to identify topics, then walks you through topic selection, card style mix (descriptive Q/A, short Q / long A, reverse, cloze, term→definition, compare/contrast), image inclusion, cards-per-topic, difficulty, language, deck name. Card generation runs as a tool-use loop: Claude can call `read_excerpt(start, end)` to verify facts in the source while writing cards, then commits the batch via `save_cards`. Cards are markdown that gets rendered to HTML for Anki; cloze markers (`{{c1::answer}}`) pass through untouched.

Card HTML/CSS lives in `templates/`. Edit and re-run; new decks pick up the changes. Stable genanki Model IDs mean existing imports keep working.

## summarize.py

```bash
# VAULT comes from .env or the environment
python summarize.py https://docs.databricks.com/aws/en/lakehouse/medallion
```

### Flow

1. **Topic selection** — same multi-select as flashcards.py.
2. **Summary level** — pick one:
   - `verbatim` — preserve original structure & wording (1:1)
   - `detailed` — comprehensive, light condensing (~70%)
   - `standard` — main ideas + supporting context (~40%)
   - `brief` — essential points + structure (~20%)
   - `tldr` — 3–5 bullets or one short paragraph
3. **Include images?** — if yes, up to 10 are downloaded into `<vault>/attachments/`. A regex filter drops obvious chrome (logos, favicons, share buttons) and the model gets each image's alt text + source-order ordinal so it embeds them in the right spots.
4. **Output language / extra instructions.**
5. **Concept linking — the centerpiece feature.** Claude identifies important terms, ranked by importance, and for each one **looks up whether a note already exists in your vault**. The action menu adapts:

   **For NEW concepts** (no vault file matches):
   | Option | What happens |
   |---|---|
   | External link | Render as `[Term](url)` if the source page had one |
   | Empty linked note | Create `vault/Term.md` with just the title and a link to it via `[[Term]]` |
   | Linked note from THIS page | Claude extracts relevant info from the source into a new note |
   | AI placeholder | Claude writes a brief stub from general knowledge with a "review me" callout |
   | Skip | Plain text in the summary |
   | Skip the rest | Treat all remaining concepts as skipped |

   **For EXISTING concepts** (a matching vault file was found, including case-insensitive matches):
   | Option | What happens |
   |---|---|
   | External link | Same as above |
   | **Merge** | Claude generates a merged body combining the existing note + relevant new info; you preview and accept/reject |
   | **Add this URL as another source** | Frontmatter `sources:` list grows; body unchanged |
   | **Link to existing note as-is** | Wikilink in summary; no file changes |
   | Skip | Plain text in the summary |
   | Skip the rest | Treat all remaining concepts as skipped |

6. **Merge accept/reject.** When you pick "Merge", Claude generates the proposed merged body, then shows it side-by-side with the existing body. You choose:

   - **Accept** → write the merged version (with all source URLs in frontmatter, AI-placeholder callout removed if it was there).
   - **No, just add the URL** → falls back to the URL-only update.
   - **No, skip linking entirely** → plain text in summary, no file change.

7. The summary is generated with the linking decisions baked in — Claude inserts each link at its natural first-mention point as it writes.

### Title polishing

Concept terms (and the summary filename when derived from page title) run through `smart_title()`: capitalizes lowercase words, lowercases small words in the middle (`the`, `of`, `and` …), but **leaves anything with existing capitals alone**. So:

- `machine learning` → `Machine Learning`
- `AI ethics` → `AI Ethics` _(AI preserved)_
- `the rise of LLMs` → `The Rise of LLMs`
- `iPhone applications` → `iPhone Applications`

The model is also explicitly instructed to keep terms short (1–4 words) and use canonical casing for acronyms (AI, API, ETL, ML, GPU, etc.) and product names (iPhone, scikit-learn, PostgreSQL).

### Frontmatter & multi-source tracking

Notes get YAML frontmatter with `sources:` as a list:

```yaml
---
sources:
  - "https://docs.databricks.com/aws/en/lakehouse/medallion"
  - "https://www.databricks.com/glossary/medallion-architecture"
date: 2026-04-27
---
```

Older `source: <url>` (singular) frontmatter is read on merge — both shapes work, but new writes always use the `sources:` list. URLs are deduped on union (existing first, then new).

### File location preservation

If your vault has `bronze layer.md` and the model returns `bronze layer` → `Bronze Layer` after polishing, `summarize.py` updates the existing file at its existing path rather than creating `Bronze Layer.md` next to it. Obsidian wikilinks resolve case-insensitively.

### Output structure

```
<vault>/
├── <Page Title>.md         # the summary, with YAML frontmatter
├── <Concept A>.md          # filled-from-source / merged / etc.
├── <Concept B>.md
└── attachments/
    └── <slug>-NN.svg       # source-order numbering, only if you opted in
```

`--overwrite` controls whether the _summary file_ clobbers an existing one. Concept merges always overwrite when you accept them (that's the whole point).

### How the API budget breaks down

Per run, typically:

1. Topic extraction
2. Concept extraction (with link preservation in source text + URL absolutization)
3. Concept body batch — fills `from_source`, `placeholder`, AND `merge` notes in one call
4. Summary generation

= 4 calls. Big vaults with many merges still fit in 4 calls because the merge prompt batches all existing-body inputs together.

## Package layout

```
flashcards/
├── flashcards.py
├── summarize.py
├── requirements.txt
├── .env.example
├── README.md
├── test_smoke.py
├── ankiller/                  # shared package
│   ├── images.py              # extract_images — your version, not shipped here
│   ├── image_context.py       # alt-text map + chrome-image heuristic
│   ├── fetch.py               # fetch_page_full, browser headers, link absolutizer
│   ├── render.py              # md_to_html, strip_code_fences  (renamed from markdown.py)
│   ├── topics.py              # extract_topics
│   ├── concepts.py            # extract_concepts, fill_concept_notes (incl. merge mode)
│   ├── obsidian.py            # safe_filename, smart_title, ExistingNote, find/parse, write_note
│   ├── agent.py               # generic Claude tool-use loop
│   ├── download.py            # download_image
│   └── cli.py                 # console, resolve_api_key, DEFAULT_MODEL
└── templates/                 # flashcards card HTML/CSS
```

## When a site blocks the fetch

Some sites return `403` to anything that doesn't look like a real browser. The fetcher reports the exact status and response body so you know what's going on; for hard blocks, fetch the page yourself and feed in the resulting URL.

## Other limits

- Trafilatura's text extraction is excellent for articles; for SPA-heavy pages it may return little. Both scripts abort if cleaned content is under 200 chars.
- Default model is `claude-sonnet-4-5`. Pass `--model claude-opus-4-7` if you want.
- Source content is truncated to 60,000 characters before going to the model.

## Tests

```bash
python test_smoke.py
```

29 tests covering: `safe_filename`, `smart_title`, `write_note` (single source / multiple sources / overwrite / target-path / sanitization), `parse_existing_note` (legacy `source:` and new `sources:` shapes, AI-placeholder detection, empty-stub detection, no-frontmatter), `find_existing_note` (case-insensitive + missing-vault), `merge_sources`, `strip_code_fences`, `md_to_html` cloze passthrough, the agent loop with mocked Claude (including unknown-tool error path), concept-extraction parsing + URL absolutization, the `merge` mode in `fill_concept_notes` (existing-body passthrough, AI-stub removal instruction), `absolutize_markdown_links`, summary prompt assembly (linked actions, image rules, alt text), the chrome heuristic, alt-map extraction, and an end-to-end deck build that cracks open the resulting `.apkg` and verifies markdown-to-HTML rendering survived.
