# flashcards & summarize

Two tools that turn a webpage into something you can actually study from:

- **`flashcards.py`** — generate an Anki deck (`.apkg`) from a URL, agent-style.
- **`summarize.py`** — generate an Obsidian markdown note from a URL, with per-concept linking decisions.

Both are interactive (`questionary`-driven), both share their fetching/topic-extraction/agent-loop building blocks via the `ankiller/` package.

## Install

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit and paste your Anthropic key
```

…or set `ANTHROPIC_API_KEY` in your shell, or pass `--api-key` at runtime. Resolution order: `--api-key` > shell env > `.env`.

## flashcards.py

```bash
python flashcards.py https://en.wikipedia.org/wiki/Photosynthesis
python flashcards.py https://example.com/article -o biology.apkg --name "Bio chapter 3"
python flashcards.py https://example.com --model claude-opus-4-7
```

It scrapes the article, asks Claude to identify topics, then walks you through:

1. **Which topics should I focus on?** (multi-select)
2. **Which kinds of cards do you want?** — descriptive Q/A, short-Q/long-A, reverse, cloze, term→definition, compare/contrast (mix freely)
3. **Include images from the page?**
4. **How many cards per topic?** — the default is computed from your topic + style picks so the deck lands in roughly 25–50 cards
5. **Difficulty / output language / extra instructions**
6. **Deck name** — pre-filled from the page's `og:title` / `<title>`

Card generation runs as a tool-use loop: Claude can call `read_excerpt(start, end)` to re-check facts in the source while writing cards, then commits the batch via `save_cards`. The model writes cards in **markdown**, which the script renders to HTML before building the deck so bold/italic/code/lists/tables show up correctly in Anki. Cloze markers (`{{c1::answer}}`) pass through untouched.

Then in Anki: **File → Import…** and pick the `.apkg`.

### Customizing the look — `templates/`

All HTML and CSS for the cards lives in `templates/`. Edit the files; re-run the script; new decks pick up the changes. The genanki Model IDs are stable, so existing imports keep working.

```
templates/
  basic/               front.html  back.html  style.css
  basic_reverse/       forward_front.html  forward_back.html
                       reverse_front.html  reverse_back.html  style.css
  cloze/               front.html  back.html  style.css
```

Templates use Anki's standard Mustache-ish syntax: `{{Front}}`, `{{Back}}`, `{{Image}}`, `{{Topic}}`, `{{cloze:Text}}`, plus `{{#Field}}…{{/Field}}` conditionals and the `{{FrontSide}}` shorthand. Override the directory with `--templates ./templates-medical`.

## summarize.py

```bash
python summarize.py https://docs.databricks.com/aws/en/lakehouse/medallion \
    --vault ~/Documents/MyVault
```

Generates an Obsidian markdown note (with frontmatter, headings, bold/italic, optional embedded images) and walks you through per-concept linking decisions.

### Flow

1. **Topic selection** — same multi-select as flashcards.py.
2. **Summary level** — pick one:
   - `verbatim` — preserve original structure & wording (1:1)
   - `detailed` — comprehensive, light condensing (~70%)
   - `standard` — main ideas + supporting context (~40%)
   - `brief` — essential points + structure (~20%)
   - `tldr` — 3–5 bullets or one short paragraph
3. **Include images?** — if yes, up to 10 are downloaded into `<vault>/attachments/` and embedded in the markdown.
4. **Output language / extra instructions.**
5. **Concept linking — the key feature.** Claude identifies important terms in the page and ranks them by importance. For each, in order of importance, you pick:

   | Option | What happens |
   |---|---|
   | **External link** | Link out to the URL the page itself pointed to (only shown when one was found) |
   | **Empty linked note** | Create `vault/Term.md` containing just `# Term` and link to it with `[[Term]]` |
   | **Linked note filled with content from THIS page** | Claude extracts the relevant info about that concept from the source page and writes it into a new note with a `> Extracted from [source](…)` quote at the top |
   | **Linked note as AI-generated placeholder** | Claude writes a brief stub from general knowledge, marked with `> [!note] AI-generated placeholder` so you know it needs review |
   | **Skip** | Leave the term as plain text in the summary |
   | **Skip the rest** | Treat all remaining concepts as skipped |

6. The summary is generated with the linking decisions baked in — Claude inserts each link at its natural first-mention point as it writes, rather than us doing post-processing regex. The wikilink target and the new note's filename go through the same `safe_filename` sanitizer, so they always resolve.

### Output structure

```
<vault>/
├── <Page Title>.md           # the summary, with YAML frontmatter
├── <Concept A>.md            # filled-from-source note
├── <Concept B>.md            # AI placeholder note
├── <Concept C>.md            # empty stub
└── attachments/
    └── <slug>-00.png         # images from the page (if you opted in)
```

By default existing files are left alone — pass `--overwrite` to clobber them.

### How concept extraction works

Concept extraction is a single API call returning JSON with `term`, `importance` (1–10), `external_url` (or null), and `one_line`. The model sees the page text **with markdown-style links preserved** (`[text](url)`), which is how it surfaces external URLs for the "external link" option. Then there's a second batched call that fills in all the `from_source` and `placeholder` notes at once, plus one call for the summary itself — typically 4 API calls total per run.

## Package layout

```
flashcards/
├── flashcards.py
├── summarize.py
├── requirements.txt
├── .env.example
├── README.md
├── test_smoke.py
├── ankiller/                  # shared package, used by both scripts
│   ├── images.py              # extract_images — modern responsive/lazy patterns
│   ├── fetch.py               # fetch_page, browser headers, title extraction
│   ├── markdown.py            # md_to_html, strip_code_fences
│   ├── topics.py              # extract_topics
│   ├── concepts.py            # extract_concepts, fill_concept_notes (summarize-only)
│   ├── obsidian.py            # safe_filename, write_note (summarize-only)
│   ├── agent.py               # generic Claude tool-use loop, READ_EXCERPT_TOOL, Done
│   ├── download.py            # download_image
│   └── cli.py                 # console, resolve_api_key, DEFAULT_MODEL
└── templates/                 # flashcards card HTML/CSS
    ├── basic/
    ├── basic_reverse/
    └── cloze/
```

## Image extraction

The `ankiller.images.extract_images(url, include_meta=False, include_srcset=False)` function handles modern image patterns:

- `<img src="…">` — basic
- `<img data-src="…">` — lazy loading (uses the real URL, not the placeholder)
- `<img srcset="…">` — responsive (picks the largest variant)
- `<source srcset="…">` inside `<picture>` — including dark-mode variants
- `<img data-original="…">` — older lazy-loading conventions

Tracking pixels and `data:` URIs are filtered out. Only images the model picks (flashcards) or that fit under the 10-image cap (summarize) get downloaded.

## When a site blocks the fetch

Some sites return `403 Forbidden` to anything that doesn't look like a real browser they've allowlisted (TLS fingerprinting, IP allowlists). The fetcher reports the exact HTTP status and the server's response so you know what's going on; if it's a hard block, you'll need to fetch the page yourself.

## Other limits

- Trafilatura's text extraction is excellent for articles; for SPA-heavy pages it may return little. Both scripts abort if cleaned content is under 200 chars.
- Default model is `claude-sonnet-4-5`. Pass `--model claude-opus-4-7` (or whichever) if you want.
- Source content is truncated to 60,000 characters before going to the model.

## Tests

```bash
python test_smoke.py
```

Covers `safe_filename`, `write_note`, `strip_code_fences`, the agent loop with a mocked Claude client (including the unknown-tool error path), concept-extraction parsing, summary-prompt assembly, and an end-to-end deck build that cracks open the resulting `.apkg` and verifies markdown-to-HTML rendering survived.
