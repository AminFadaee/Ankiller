"""Download a single image to a directory."""
from __future__ import annotations

import hashlib
import mimetypes
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx

from .cli import console
from .fetch import BROWSER_HEADERS


def download_image(
    url: str,
    dest_dir: Path,
    filename_prefix: str = "img",
) -> Optional[Path]:
    """Download one image; return local path or None on failure.

    Filename is `{filename_prefix}_{sha1(url)[:12]}{ext}` so calling twice on
    the same URL is idempotent.
    """
    try:
        with httpx.Client(follow_redirects=True, timeout=15.0, headers=BROWSER_HEADERS) as client:
            r = client.get(url)
            r.raise_for_status()
            ctype = r.headers.get("content-type", "").split(";")[0].strip()
            if not ctype.startswith("image/"):
                return None
            ext = (
                mimetypes.guess_extension(ctype)
                or Path(urlparse(url).path).suffix
                or ".img"
            )
            digest = hashlib.sha1(url.encode()).hexdigest()[:12]
            dest_dir.mkdir(parents=True, exist_ok=True)
            path = dest_dir / f"{filename_prefix}_{digest}{ext}"
            path.write_bytes(r.content)
            return path
    except Exception as exc:
        console.print(f"[yellow]  ! image skipped ({url[:60]}…): {exc}[/]")
        return None
