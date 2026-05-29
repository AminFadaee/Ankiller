from typing import List, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


def extract_images(
    url: str,
    *,
    timeout: int = 20,
    headers: Optional[dict] = None,
    unique: bool = True,
    include_meta: bool = True,
    include_srcset: bool = True,
) -> List[str]:
    if headers is None:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/123.0 Safari/537.36"
            )
        }

    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "lxml")
    found = []

    def add(link: Optional[str]):
        if not link:
            return
        full = urljoin(url, link.strip())
        found.append(full)

    for img in soup.find_all("img"):
        for attr in (
            "src",
            "data-src",
            "data-lazy-src",
            "data-original",
            "data-image",
        ):
            add(img.get(attr))

        if include_srcset:
            srcset = img.get("srcset")
            if srcset:
                for item in srcset.split(","):
                    add(item.strip().split(" ")[0])

    if include_srcset:
        for source in soup.find_all("source"):
            srcset = source.get("srcset")
            if srcset:
                for item in srcset.split(","):
                    add(item.strip().split(" ")[0])

    if include_meta:
        for meta in soup.find_all("meta"):
            prop = meta.get("property", "")
            name = meta.get("name", "")
            if prop == "og:image" or name == "twitter:image":
                add(meta.get("content"))

    if unique:
        found = list(dict.fromkeys(found))

    return found
