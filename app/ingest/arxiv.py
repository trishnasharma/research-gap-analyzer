"""Download PDFs from arXiv, and read metadata from its API (wait 3 seconds between calls).

Owner: Person A. See docs/WORKFLOW.md.

``fetch_meta`` needs no API key, so it is the fallback when Semantic Scholar rate-limits us
(without a key it answers 429 most of the time).

PDFs are stored as ``<out_dir>/<sha256>.pdf``. ``<out_dir>/index.json`` maps arXiv id ->
sha256 so a second run downloads nothing.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import httpx

from app.schemas import PaperMeta

PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"
MIN_INTERVAL_S = 3.0
USER_AGENT = "research-gap-analyzer/0.1 (COMS 6998 course project)"
PDF_DIR = Path("data/pdfs")
API_URL = "https://export.arxiv.org/api/query"
API_BATCH = 50
RAW_DIR = Path("data/raw")
RETRY_STATUS = {429, 500, 502, 503, 504}
ATOM = "{http://www.w3.org/2005/Atom}"

_last_call = 0.0


class PdfNotFound(RuntimeError):
    """arXiv has no PDF for this id (withdrawn, wrong id, or the response was not a PDF)."""


def _wait(sleep=time.sleep, clock=time.monotonic) -> None:
    global _last_call
    remaining = MIN_INTERVAL_S - (clock() - _last_call)
    if _last_call and remaining > 0:
        sleep(remaining)
    _last_call = clock()


def _get(client: httpx.Client, url: str, *, sleep=time.sleep, tries: int = 3, **kwargs) -> httpx.Response:
    """Rate-limited GET; retries on 429 / 5xx with a growing pause, then returns the last response."""
    delay = 10.0
    for attempt in range(tries):
        _wait(sleep)
        resp = client.get(url, headers={"User-Agent": USER_AGENT}, **kwargs)
        if resp.status_code not in RETRY_STATUS or attempt == tries - 1:
            break
        sleep(delay)
        delay *= 2
    return resp


def bare_id(arxiv_id: str) -> str:
    """"arxiv:2306.14048v3" / "2306.14048v3" -> "2306.14048"."""
    return re.sub(r"v\d+$", "", arxiv_id.strip().split(":", 1)[-1])


def entry_to_meta(entry: ET.Element) -> PaperMeta:
    """One Atom <entry> from the arXiv API -> PaperMeta."""
    def text(tag: str) -> str:
        el = entry.find(f"{ATOM}{tag}")
        return re.sub(r"\s+", " ", el.text or "").strip() if el is not None else ""

    arxiv_id = bare_id(text("id").rsplit("/abs/", 1)[-1])
    journal = entry.find("{http://arxiv.org/schemas/atom}journal_ref")
    published = text("published")
    return PaperMeta(
        paper_id=f"arxiv:{arxiv_id}",
        title=text("title"),
        year=int(published[:4]) if published[:4].isdigit() else None,
        venue=(journal.text or "").strip() or None if journal is not None else None,
        arxiv_id=arxiv_id,
        abstract=text("summary") or None,
    )


def fetch_meta(
    arxiv_ids: list[str],
    *,
    client: Optional[httpx.Client] = None,
    raw_dir: Optional[Path] = RAW_DIR,
    sleep=time.sleep,
) -> list[PaperMeta]:
    """Metadata from the arXiv API (no key needed), in the order asked. Unknown ids are skipped.

    The Atom responses are cached under ``raw_dir``; ``published_dates`` reads them back.
    """
    ids = [bare_id(i) for i in arxiv_ids]
    own_client = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    found: dict[str, PaperMeta] = {}
    try:
        for start in range(0, len(ids), API_BATCH):
            chunk = ids[start : start + API_BATCH]
            cache = None
            if raw_dir:
                digest = hashlib.sha256(",".join(chunk).encode()).hexdigest()[:16]
                cache = Path(raw_dir) / f"arxiv_meta_{digest}.xml"
            if cache is not None and cache.exists():
                xml = cache.read_text(encoding="utf-8")
            else:
                resp = _get(client, API_URL, sleep=sleep, params={"id_list": ",".join(chunk), "max_results": len(chunk)})
                resp.raise_for_status()
                xml = resp.text
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(xml, encoding="utf-8")
            for entry in ET.fromstring(xml).iter(f"{ATOM}entry"):
                if entry.find(f"{ATOM}title") is None or "/abs/" not in (entry.findtext(f"{ATOM}id") or ""):
                    continue  # arXiv reports a bad id as an "Error" entry
                meta = entry_to_meta(entry)
                found[meta.arxiv_id] = meta
    finally:
        if own_client:
            client.close()
    return [found[i] for i in ids if i in found]


def _read_index(out_dir: Path) -> dict[str, str]:
    path = out_dir / "index.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pdf_hash(pdf_path: Path) -> str:
    """The sha256 a stored PDF is named after (the extract-once cache keys on this)."""
    return Path(pdf_path).stem


def download_pdf(
    arxiv_id: str,
    out_dir: Path,
    *,
    client: Optional[httpx.Client] = None,
    sleep=time.sleep,
) -> Path:
    """Fetch one PDF and return its path. Raises ``PdfNotFound`` when arXiv has none."""
    out_dir = Path(out_dir)
    index = _read_index(out_dir)
    known = index.get(arxiv_id)
    if known and (out_dir / f"{known}.pdf").exists():
        return out_dir / f"{known}.pdf"

    own_client = client is None
    client = client or httpx.Client(timeout=120, follow_redirects=True)
    try:
        resp = _get(client, PDF_URL.format(arxiv_id=arxiv_id), sleep=sleep)
    finally:
        if own_client:
            client.close()
    if resp.status_code == 404 or (resp.status_code == 200 and not resp.content.startswith(b"%PDF")):
        raise PdfNotFound(arxiv_id)
    resp.raise_for_status()

    digest = hashlib.sha256(resp.content).hexdigest()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{digest}.pdf"
    path.write_bytes(resp.content)
    index[arxiv_id] = digest
    (out_dir / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    return path


def download_all(
    metas: list[PaperMeta],
    out_dir: Path = PDF_DIR,
    *,
    client: Optional[httpx.Client] = None,
    sleep=time.sleep,
    failures: Optional[dict[str, str]] = None,
) -> list[PaperMeta]:
    """Copies of ``metas`` with ``pdf_path`` set, or ``abstract_only=True`` where no PDF exists.

    One paper failing (network error, arXiv still refusing after the retries) does not stop the
    run: it is marked ``abstract_only`` and, if ``failures`` is given, recorded there as
    {paper_id: reason} so the caller can report it and a re-run can try again.
    """
    out: list[PaperMeta] = []
    for meta in metas:
        path: Optional[Path] = None
        if meta.arxiv_id:
            try:
                path = download_pdf(meta.arxiv_id, out_dir, client=client, sleep=sleep)
            except PdfNotFound:
                path = None
            except httpx.HTTPError as exc:
                if failures is not None:
                    failures[meta.paper_id] = f"{type(exc).__name__}: {exc}"[:200]
        out.append(
            meta.model_copy(
                update={"pdf_path": str(path) if path else None, "abstract_only": path is None}
            )
        )
    return out
