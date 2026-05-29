"""Image metadata helpers — alt-text mapping and chrome detection.

Complements user-owned `images.py` (which extracts URL lists) by adding
the per-image context summarize.py needs to place images intelligently.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

# Word-boundary substring match: catches /logo/, -logo., _logo_, .logo, logos
# but NOT monologue, catalog, iconography, etc.
_CHROME_URL_PATTERNS = re.compile(
    r"\b(?:logos?|favicons?|avatars?|sprites?|emoji|icons?|"
    r"social[-_]?(?:share|icon|button)|spinners?|loaders?|"
    r"placeholders?|thumbnails?)\b",
    re.IGNORECASE,
)

_CHROME_ALT_PATTERNS = re.compile(
    r"\b(?:logos?|icons?|avatars?|menu|toggle|"
    r"share\s+(?:button|on)|social\s+media|"
    r"navigation|breadcrumb|sidebar)\b",
    re.IGNORECASE,
)


def extract_image_alt_map(raw_html: str, base_url: str) -> dict[str, str]:
    """Return {absolute_url: alt} for URLs found on <img> tags, in source order.

    Mirrors the URL-discovery logic in user-owned `images.py` so any URL
    `extract_images()` returned can be looked up here.

    A single <img> tag may contribute multiple URLs (e.g. src=placeholder.gif +
    data-src=real.png for lazy loading). All such URLs share the tag's alt text.
    """
    soup = BeautifulSoup(raw_html, "lxml")
    out: dict[str, str] = {}
    for img in soup.find_all("img"):
        alt = (img.get("alt") or "").strip()
        for attr in ("src", "data-src", "data-lazy-src", "data-original", "data-image"):
            href = img.get(attr)
            if not href:
                continue
            full = urljoin(base_url, href.strip())
            # First seen wins — don't overwrite if another tag had this URL
            out.setdefault(full, alt)
    return out


def is_likely_chrome(url: str, alt: str = "") -> bool:
    """Heuristic: is this URL+alt a logo/icon/UI element rather than article content?

    False positives are possible (an article literally about icon design might
    have its diagrams filtered) but in practice this drops the obvious offenders
    that the model would otherwise embed inappropriately.
    """
    if _CHROME_URL_PATTERNS.search(url):
        return True
    if alt and _CHROME_ALT_PATTERNS.search(alt):
        return True
    return False
