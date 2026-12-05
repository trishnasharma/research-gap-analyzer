"""Search OpenAlex. Used as a second source when verifying empty coverage cells.

Owner: Person A. Its search covers titles, abstracts and full text.

Without a key, all requests from one IP address share a small daily budget (about 100
searches at the time of writing), which a full verification run exceeds. Get a free key at
https://openalex.org/settings/api and set OPENALEX_API_KEY in .env. Responses are cached under
``data/raw``, so a run cut short by the budget picks up where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import httpx

BASE_URL = "https://api.openalex.org"
SELECT = "id,title,publication_date,publication_year,abstract_inverted_index,ids,primary_location"
RAW_DIR = Path("data/raw")


def abstract_text(inverted_index: Optional[dict[str, list[int]]]) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not inverted_index:
        return ""
    words = sorted((pos, word) for word, positions in inverted_index.items() for pos in positions)
    return " ".join(word for _pos, word in words)


def arxiv_id(work: dict[str, Any]) -> Optional[str]:
    """arXiv id of an OpenAlex work, from its ids, landing page or arXiv DOI; None if not on arXiv."""
    candidates = [
        (work.get("ids") or {}).get("arxiv"),
        (work.get("primary_location") or {}).get("landing_page_url"),
        (work.get("ids") or {}).get("doi"),
    ]
    for value in candidates:
        match = re.search(r"arxiv(?:\.org/abs/|\.)(\d{4}\.\d{4,5})", value or "", re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def search_raw(
    query: str,
    limit: int = 25,
    *,
    client: Optional[httpx.Client] = None,
    raw_dir: Optional[Path] = RAW_DIR,
    sleep=time.sleep,
) -> list[dict[str, Any]]:
    """GET /works?search=... -> raw work objects (title + abstract full-text search)."""
    params = {"search": query, "per-page": min(limit, 200), "select": SELECT}
    cache = None
    if raw_dir:
        digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
        cache = Path(raw_dir) / f"openalex_search_{digest}.json"
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))["results"][:limit]
    auth = {k: v for k, v in (("api_key", os.getenv("OPENALEX_API_KEY")), ("mailto", os.getenv("OPENALEX_MAILTO"))) if v}
    own_client = client is None
    client = client or httpx.Client(timeout=60)
    try:
        delay = 1.0
        for attempt in range(5):
            resp = client.get(f"{BASE_URL}/works", params={**params, **auth})
            if resp.status_code not in (500, 502, 503, 504) or attempt == 4:
                break
            sleep(delay)
            delay *= 2
        resp.raise_for_status()
        data = resp.json()
    finally:
        if own_client:
            client.close()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data), encoding="utf-8")
        sleep(0.2)
    return (data.get("results") or [])[:limit]
