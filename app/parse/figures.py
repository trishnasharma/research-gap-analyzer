"""Extract figure images (for the architecture pass) with PyMuPDF.

Owner: Person A. See docs/WORKFLOW.md.

Embedded raster images come out at their original resolution, largest first. Many arXiv
figures are vector drawings that PyMuPDF does not list as images, so when the chosen pages
hold no usable raster image, the first pages carrying a figure caption are rendered whole to
PNG instead: the vision model still gets the figure, with the surrounding text.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pymupdf

MIN_SIDE_PX = 150
RENDER_DPI = 130
MAX_PAGE_RENDERS = 2
_CAPTION = re.compile(r"^\s*(Figure|Fig\.)\s*\d+", re.MULTILINE)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def find_pages(pdf_path: Path, anchors: list[str], span: int = 2) -> list[int]:
    """0-based pages from the first one containing any anchor text, ``span`` pages long.

    Pass the method section's heading (and a sentence from it) as anchors to get its pages.
    """
    wanted = [_norm(a) for a in anchors if a and a.strip()]
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text = _norm(page.get_text())
            if any(a in text for a in wanted):
                return list(range(i, min(i + span, doc.page_count)))
    return []


def extract_figures(
    pdf_path: Path,
    out_dir: Path,
    *,
    pages: Optional[list[int]] = None,
    max_figures: int = 4,
) -> list[Path]:
    """Write up to ``max_figures`` PNGs to ``out_dir`` and return their paths.

    ``pages`` are 0-based; the default is the first six pages, where the method overview
    figure nearly always sits. Files are named ``<pdf stem>_p<page>_<n>.png``.
    """
    pdf_path, out_dir = Path(pdf_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    found: list[tuple[int, int, pymupdf.Pixmap]] = []  # (area, page, pixmap)
    with pymupdf.open(pdf_path) as doc:
        pages = [p for p in (pages if pages is not None else range(6)) if 0 <= p < doc.page_count]
        seen: set[int] = set()
        for pno in pages:
            for img in doc[pno].get_images(full=True):
                xref = img[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    pix = pymupdf.Pixmap(doc, xref)
                    if min(pix.width, pix.height) < MIN_SIDE_PX or pix.colorspace is None:
                        continue  # too small to be a figure, or a stencil mask
                    if pix.n - pix.alpha > 3:  # CMYK -> RGB, PNG cannot store CMYK
                        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                except (RuntimeError, ValueError):
                    continue  # an image PyMuPDF cannot decode
                found.append((pix.width * pix.height, pno, pix))

        paths: list[Path] = []
        if found:
            found.sort(key=lambda t: -t[0])
            for n, (_area, pno, pix) in enumerate(found[:max_figures]):
                path = out_dir / f"{pdf_path.stem}_p{pno + 1}_{n}.png"
                pix.save(path)
                paths.append(path)
        else:
            captioned = [p for p in pages if _CAPTION.search(doc[p].get_text())]
            for pno in (captioned or pages[:1])[:MAX_PAGE_RENDERS]:
                path = out_dir / f"{pdf_path.stem}_p{pno + 1}_page.png"
                doc[pno].get_pixmap(dpi=RENDER_DPI).save(path)
                paths.append(path)
    return paths
