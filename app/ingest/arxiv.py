"""Download PDFs from arXiv (wait 3 seconds between calls).

Owner: Person A. See docs/WORKFLOW.md.

PDFs are stored as ``<out_dir>/<sha256>.pdf``. ``<out_dir>/index.json`` maps arXiv id ->
sha256 so a second run downloads nothing.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import httpx

from app.schemas import PaperMeta

PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"
MIN_INTERVAL_S = 3.0
USER_AGENT = "research-gap-analyzer/0.1 (COMS 6998 course project)"
PDF_DIR = Path("data/pdfs")

_last_call = 0.0


class PdfNotFound(RuntimeError):
    """arXiv has no PDF for this id (withdrawn, wrong id, or the response was not a PDF)."""


def _wait(sleep=time.sleep, clock=time.monotonic) -> None:
    global _last_call
    remaining = MIN_INTERVAL_S - (clock() - _last_call)
    if _last_call and remaining > 0:
        sleep(remaining)
    _last_call = clock()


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
        _wait(sleep)
        resp = client.get(PDF_URL.format(arxiv_id=arxiv_id), headers={"User-Agent": USER_AGENT})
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
) -> list[PaperMeta]:
    """Copies of ``metas`` with ``pdf_path`` set, or ``abstract_only=True`` where no PDF exists."""
    out: list[PaperMeta] = []
    for meta in metas:
        path: Optional[Path] = None
        if meta.arxiv_id:
            try:
                path = download_pdf(meta.arxiv_id, out_dir, client=client, sleep=sleep)
            except PdfNotFound:
                path = None
        out.append(
            meta.model_copy(
                update={"pdf_path": str(path) if path else None, "abstract_only": path is None}
            )
        )
    return out
