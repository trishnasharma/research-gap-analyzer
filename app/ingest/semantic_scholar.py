"""Search Semantic Scholar and fetch metadata, abstracts, citations and PDF links.

Owner: Person A. See docs/WORKFLOW.md.

Raw API responses are saved under ``data/raw/`` so nothing is fetched twice and the
fields that ``PaperMeta`` does not carry (citation count, SPECTER2 embedding,
publication date, open-access PDF link) stay available to later steps.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

import httpx

from app import config
from app.schemas import PaperMeta

BASE_URL = "https://api.semanticscholar.org/graph/v1"
FIELDS = (
    "title,year,venue,abstract,externalIds,openAccessPdf,citationCount,"
    "publicationDate,embedding.specter_v2"
)
SEARCH_FIELDS = "title,year,venue,abstract,externalIds,openAccessPdf,citationCount,publicationDate"
BATCH_SIZE = 500
PAGE_SIZE = 100
RAW_DIR = Path("data/raw")
MAX_RETRIES = 6
RETRY_STATUS = {429, 500, 502, 503, 504}
_VERSION = re.compile(r"v\d+$")


class SemanticScholarError(RuntimeError):
    pass


def to_s2_id(paper_id: str) -> str:
    """Our id ("arxiv:2306.14048", "s2:<hash>") or a bare arXiv id -> the id form S2 expects."""
    pid = paper_id.strip()
    prefix, _, rest = pid.partition(":")
    if rest and prefix.lower() == "arxiv":
        return f"ARXIV:{_VERSION.sub('', rest)}"
    if rest and prefix.lower() == "s2":
        return rest
    if rest:  # DOI:, CorpusId:, ... passed through unchanged
        return pid
    if pid[:4].isdigit() and "." in pid:  # bare arXiv id; S2 wants it without the version
        return f"ARXIV:{_VERSION.sub('', pid)}"
    return pid


def to_meta(raw: dict[str, Any]) -> PaperMeta:
    """One S2 paper object -> PaperMeta. Papers with an arXiv id get an ``arxiv:`` paper_id."""
    arxiv_id = (raw.get("externalIds") or {}).get("ArXiv")
    s2_id = raw.get("paperId")
    return PaperMeta(
        paper_id=f"arxiv:{arxiv_id}" if arxiv_id else f"s2:{s2_id}",
        title=raw.get("title") or "",
        year=raw.get("year"),
        venue=raw.get("venue") or None,
        arxiv_id=arxiv_id,
        s2_id=s2_id,
        abstract=raw.get("abstract") or None,
    )


def _headers() -> dict[str, str]:
    key = config.SEMANTIC_SCHOLAR_API_KEY
    return {"x-api-key": key} if key else {}


def _request(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    sleep=time.sleep,
    **kwargs: Any,
) -> Any:
    """One API call with exponential backoff on 429 and 5xx (honours Retry-After)."""
    delay = 1.0
    for attempt in range(MAX_RETRIES):
        resp = client.request(method, f"{BASE_URL}{path}", headers=_headers(), **kwargs)
        if resp.status_code not in RETRY_STATUS:
            if resp.status_code >= 400:
                raise SemanticScholarError(f"{method} {path} -> {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        if attempt == MAX_RETRIES - 1:
            break
        retry_after = resp.headers.get("Retry-After", "")
        sleep(float(retry_after) if retry_after.isdigit() else delay)
        delay = min(delay * 2, 60.0)
    raise SemanticScholarError(f"{method} {path} still failing after {MAX_RETRIES} attempts")


def _cache_path(raw_dir: Path, kind: str, key: Any) -> Path:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return raw_dir / f"s2_{kind}_{digest}.json"


def _cached(path: Optional[Path]) -> Any:
    if path is not None and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _save(path: Optional[Path], payload: Any) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")


def fetch_batch_raw(
    paper_ids: list[str],
    *,
    client: Optional[httpx.Client] = None,
    raw_dir: Optional[Path] = RAW_DIR,
    sleep=time.sleep,
) -> list[Optional[dict[str, Any]]]:
    """Raw S2 objects in the same order as ``paper_ids``; ``None`` where S2 has no match."""
    ids = [to_s2_id(p) for p in paper_ids]
    own_client = client is None
    client = client or httpx.Client(timeout=60)
    out: list[Optional[dict[str, Any]]] = []
    try:
        for start in range(0, len(ids), BATCH_SIZE):
            chunk = ids[start : start + BATCH_SIZE]
            path = _cache_path(raw_dir, "batch", [chunk, FIELDS]) if raw_dir else None
            data = _cached(path)
            if data is None:
                data = _request(
                    client, "POST", "/paper/batch",
                    params={"fields": FIELDS}, json={"ids": chunk}, sleep=sleep,
                )
                _save(path, data)
                if start + BATCH_SIZE < len(ids):
                    sleep(1.0)
            out.extend(data)
    finally:
        if own_client:
            client.close()
    return out


def fetch_batch(
    paper_ids: list[str],
    *,
    client: Optional[httpx.Client] = None,
    raw_dir: Optional[Path] = RAW_DIR,
    sleep=time.sleep,
) -> list[PaperMeta]:
    """POST /graph/v1/paper/batch (up to 500 ids per call).

    Ids S2 does not know are skipped; compare lengths (or use ``fetch_batch_raw``) to see which.
    """
    raws = fetch_batch_raw(paper_ids, client=client, raw_dir=raw_dir, sleep=sleep)
    return [to_meta(r) for r in raws if r]


def search_raw(
    topic: str,
    limit: int = 50,
    *,
    year: Optional[str] = None,
    client: Optional[httpx.Client] = None,
    raw_dir: Optional[Path] = RAW_DIR,
    sleep=time.sleep,
) -> list[dict[str, Any]]:
    """Raw relevance-search hits. ``year`` takes S2's range syntax, e.g. "2023-2026" or "2024-"."""
    own_client = client is None
    client = client or httpx.Client(timeout=60)
    hits: list[dict[str, Any]] = []
    try:
        offset = 0
        while len(hits) < limit:
            params: dict[str, Any] = {
                "query": topic,
                "fields": SEARCH_FIELDS,
                "offset": offset,
                "limit": min(PAGE_SIZE, limit - len(hits)),
            }
            if year:
                params["year"] = year
            path = _cache_path(raw_dir, "search", params) if raw_dir else None
            data = _cached(path)
            if data is None:
                data = _request(client, "GET", "/paper/search", params=params, sleep=sleep)
                _save(path, data)
                sleep(1.0)
            page = data.get("data") or []
            hits.extend(page)
            if not page or data.get("next") is None:
                break
            offset = data["next"]
    finally:
        if own_client:
            client.close()
    return hits[:limit]


def search(
    topic: str,
    limit: int = 50,
    *,
    year: Optional[str] = None,
    client: Optional[httpx.Client] = None,
    raw_dir: Optional[Path] = RAW_DIR,
    sleep=time.sleep,
) -> list[PaperMeta]:
    """GET /graph/v1/paper/search (100 per page). Respect ~1 req/s with an API key."""
    raws = search_raw(topic, limit, year=year, client=client, raw_dir=raw_dir, sleep=sleep)
    return [to_meta(r) for r in raws]
