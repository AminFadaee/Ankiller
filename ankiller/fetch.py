"""Fetching pages: browser headers, title extraction, trafilatura wrapper."""

from __future__ import annotations

import html as html_lib
import re
from pathlib import Path
from typing import Optional, Union
from urllib.parse import urljoin

import httpx
import trafilatura

# Browser-mimicking headers. trafilatura's built-in fetcher uses a generic UA
# that many sites 403 on; httpx with a realistic header set gets through far
# more often.
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Upgrade-Insecure-Requests": "1",
}


def extract_title(raw_html: str) -> str:
    """Pull page title from raw HTML. Tries og:title first, then <title>."""
    for pattern in (
        r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:title["\']',
    ):
        m = re.search(pattern, raw_html, flags=re.IGNORECASE)
        if m:
            return html_lib.unescape(m.group(1)).strip()
    m = re.search(
        r"<title[^>]*>(.*?)</title>", raw_html, flags=re.IGNORECASE | re.DOTALL
    )
    if m:
        return html_lib.unescape(re.sub(r"\s+", " ", m.group(1))).strip()
    return ""


def fetch_html(url: str) -> str:
    """Fetch raw HTML, with browser headers and a trafilatura fallback."""
    primary_error: Optional[str] = None
    try:
        with httpx.Client(
            follow_redirects=True, timeout=30.0, headers=BROWSER_HEADERS
        ) as c:
            r = c.get(url)
            if r.status_code == 200 and len(r.text) > 200:
                return r.text
            if r.status_code == 200:
                # 200 but tiny body — probably an SPA shell. Try trafilatura.
                trafi = trafilatura.fetch_url(url)
                if trafi and len(trafi) > len(r.text):
                    return trafi
                return r.text
            body_preview = (r.text or "").strip()[:200] or "(empty body)"
            primary_error = (
                f"HTTP {r.status_code} from {url}\n"
                f"  Server response: {body_preview!r}\n"
                f"  This site appears to block automated requests."
            )
    except httpx.HTTPError as e:
        primary_error = f"Network error contacting {url}: {e}"

    trafi = trafilatura.fetch_url(url)
    if trafi:
        return trafi
    raise RuntimeError(primary_error or f"Could not fetch {url}")


def fetch_page(url: str, with_links: bool = False) -> tuple[str, str]:
    """Return (title, clean_text) for a URL.

    If with_links=True, the text retains markdown-style [text](url) links —
    useful when the consumer needs to know which terms had external references
    in the source page.
    """
    raw = fetch_html(url)
    title = extract_title(raw)
    text = (
        trafilatura.extract(
            raw,
            include_links=with_links,
            include_images=False,
            include_tables=True,
            favor_recall=True,
        )
        or ""
    )
    return title, text.strip()


def fetch_page_full(url: str) -> dict:
    """Fetch once, return everything summarize.py needs.

    Avoids duplicate HTTP fetches when a caller needs raw HTML (for image
    metadata extraction) plus both link-preserving and clean text views.

    Returns dict with keys: title, raw_html, clean_text, text_with_links.
    `text_with_links` has all `[text](href)` URLs absolutized against `url` —
    Obsidian can't resolve relative paths, so this matters.
    """
    raw = fetch_html(url)
    common = dict(include_images=False, include_tables=True, favor_recall=True)
    clean = trafilatura.extract(raw, include_links=False, **common) or ""
    with_links = trafilatura.extract(raw, include_links=True, **common) or ""
    return {
        "title": extract_title(raw),
        "raw_html": raw,
        "clean_text": clean.strip(),
        "text_with_links": absolutize_markdown_links(with_links.strip(), url),
    }


# Inline markdown links: [text](url). Captures text and URL separately so we
# can rebuild with the URL absolutized. `[^)]+` for the URL is good enough —
# real-world href values don't contain literal `)`, and trafilatura wouldn't
# emit one if they did.
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")


def absolutize_markdown_links(text: str, base_url: str) -> str:
    """Resolve relative URLs inside [text](url) markdown links.

    `urljoin` handles every case correctly:
      - relative path     → absolute URL
      - already absolute  → unchanged
      - schemeless //host → scheme inherited from base
      - #anchor           → base + #anchor
    """

    def _sub(m: re.Match) -> str:
        link_text, href = m.group(1), m.group(2).strip()
        return f"[{link_text}]({urljoin(base_url, href)})"

    return _MARKDOWN_LINK_RE.sub(_sub, text)


# ─── Local markdown file support ────────────────────────────────────────────


def _strip_yaml_frontmatter(text: str) -> str:
    """Remove `--- ... ---` YAML frontmatter at the start of a markdown file.

    A vault note typically starts with sources/date metadata that's not real
    content — feeding it to the model wastes context and pollutes concept
    extraction. This is a separate copy of the logic from obsidian.py so the
    two modules don't have to import each other.
    """
    if not text.startswith("---"):
        return text
    rest = text[3:]
    if rest.startswith("\r\n"):
        rest = rest[2:]
    elif rest.startswith("\n"):
        rest = rest[1:]
    else:
        return text
    m = re.search(r"\r?\n---\s*(?:\r?\n|\Z)", rest)
    if not m:
        return text
    return rest[m.end() :].lstrip()


def _extract_md_title(body: str, fallback: str) -> str:
    """Pull the title from a markdown body — first H1, else the fallback."""
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
        if s and not s.startswith("#"):
            # Hit real content before any heading — give up, use fallback.
            break
    return fallback


def load_markdown_file(path: Union[str, Path]) -> dict:
    """Load a local markdown file, return the same shape as fetch_page_full.

    Returns dict with keys: title, raw_html, clean_text, text_with_links,
    source_url. The source_url is a `file://` URI built from the absolute
    path — it's a valid URI for frontmatter / urljoin / wikilink purposes.

    The body has any YAML frontmatter stripped (vault notes often have a
    `sources:` / `date:` block that isn't real content). Markdown links are
    absolutized against the file's path so relative `./other.md` references
    resolve to `file://...` URIs that other tools can at least display, even
    if they can't be opened from a browser.
    """
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Markdown file not found: {p}")
    if not p.is_file():
        raise ValueError(f"Not a regular file: {p}")

    raw = p.read_text(encoding="utf-8")
    body = _strip_yaml_frontmatter(raw)
    if not body.strip():
        raise ValueError(f"File is empty after stripping frontmatter: {p}")

    title = _extract_md_title(body, fallback=p.stem)
    source_url = p.as_uri()  # file:///abs/path/to.md

    # Absolutize any relative links against the file's location. urljoin will
    # turn `./other.md` into `file:///abs/path/other.md` — not a clickable URL
    # in a browser, but a valid URI that downstream code can handle.
    text_with_links = absolutize_markdown_links(body, source_url)

    return {
        "title": title,
        "raw_html": "",  # no remote images to chrome-filter; alt-map will be empty
        "clean_text": body.strip(),
        "text_with_links": text_with_links.strip(),
        "source_url": source_url,
    }


def load_source(
    url: Optional[str] = None, file: Optional[Union[str, Path]] = None
) -> dict:
    """Unified entry point: load from URL OR local markdown file.

    Exactly one of `url`/`file` must be given. Returns the same shape as
    fetch_page_full, plus a `source_url` key that callers should use as the
    canonical URL for frontmatter, link absolutization, etc. (For URLs this
    is just the input URL; for files it's a `file://` URI.)
    """
    if (url is None) == (file is None):
        raise ValueError("Specify exactly one of url or file (got neither or both).")
    if url is not None:
        page = fetch_page_full(url)
        page["source_url"] = url
        return page
    return load_markdown_file(file)
