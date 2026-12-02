"""Send a PDF to GROBID and turn the TEI XML into sections.

Owner: Person A. See docs/WORKFLOW.md.

Section names are canonical: abstract, introduction, related_work, method, experiments,
results, limitations, conclusion, appendix (plus ``other`` for anything left over).
When GROBID's headings give us neither a method nor an experiments section, the paper is
returned as ``{"abstract": ..., "full_text": ...}`` instead, so extraction never runs on a
paper with its core silently missing.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import httpx

from app import config
from app.schemas import PaperMeta, ParsedPaper

TEI = "{http://www.tei-c.org/ns/1.0}"
PARSED_DIR = Path("data/parsed")
CANONICAL = (
    "abstract", "introduction", "related_work", "method", "experiments",
    "results", "limitations", "conclusion", "appendix", "other",
)

# First match wins, so order matters: "Experimental Results" is experiments, "Limitations and
# Future Work" is limitations, "Conclusion and Future Work" is conclusion.
KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("appendix", ("appendix", "supplementary", "supplemental")),
    ("limitations", ("limitation",)),
    ("conclusion", ("conclusion", "concluding")),
    ("limitations", ("future work", "future direction")),
    ("introduction", ("introduction",)),
    ("related_work", ("related work", "prior work", "literature", "background", "preliminar")),
    ("experiments", ("experiment", "evaluation", "empirical", "setup", "implementation detail", "benchmark")),
    ("results", ("result", "analysis", "ablation", "discussion", "finding")),
    ("method", ("method", "approach", "proposed", "framework", "algorithm", "design", "architecture")),
]
_BEFORE_METHOD = (None, "introduction", "related_work")


def canonical_section(head: str) -> Optional[str]:
    """Heading text -> canonical section name, or None when no keyword matches."""
    h = re.sub(r"\s+", " ", head).strip().lower()
    for name, words in KEYWORDS:
        if any(w in h for w in words):
            return name
    return None


def _text(el: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _div_body(div: ET.Element) -> str:
    """Paragraphs, formulas and list items of one <div>, in document order, without its <head>."""
    parts = []
    for child in div:
        if child.tag in (f"{TEI}head", f"{TEI}div", f"{TEI}figure"):
            continue
        text = _text(child)
        if text:
            parts.append(text)
    return "\n".join(parts)


def _table_text(fig: ET.Element) -> str:
    head = fig.find(f"{TEI}head")
    desc = fig.find(f"{TEI}figDesc")
    title = " ".join(t for t in (_text(head) if head is not None else "", _text(desc) if desc is not None else "") if t)
    rows = [
        " | ".join(_text(cell) for cell in row.iter(f"{TEI}cell"))
        for row in fig.iter(f"{TEI}row")
    ]
    return "\n".join(x for x in [title, *rows] if x)


def tei_to_parsed(paper_id: str, tei_xml: str) -> ParsedPaper:
    """GROBID TEI XML -> ParsedPaper. Pure function: no network, used directly by the tests."""
    root = ET.fromstring(tei_xml)
    chunks: dict[str, list[str]] = {}

    abstract = root.find(f".//{TEI}profileDesc/{TEI}abstract")
    if abstract is not None and _text(abstract):
        chunks["abstract"] = [_text(abstract)]

    def add(name: str, head: str, body: str) -> None:
        text = "\n".join(x for x in (head, body) if x)
        if text:
            chunks.setdefault(name, []).append(text)

    current: Optional[str] = None
    by_number: dict[str, str] = {}  # top-level section number -> canonical name
    body = root.find(f".//{TEI}text/{TEI}body")
    for div in (body.iter(f"{TEI}div") if body is not None else []):
        head_el = div.find(f"{TEI}head")
        head = _text(head_el) if head_el is not None else ""
        number = (head_el.get("n") or "").strip(". ") if head_el is not None else ""
        matched = canonical_section(head) if head else None
        if re.fullmatch(r"[A-Z](\.\d+)*", number):  # lettered sections ("A", "B.2") are appendices
            add("appendix", head, _div_body(div))
            continue
        if "." in number:  # subsection: stays with its parent, except an explicit limitations heading
            parent = by_number.get(number.split(".")[0], current)
            name = "limitations" if matched == "limitations" else parent or matched or "other"
        else:
            if matched:
                name = matched
            elif not head:
                name = current or "other"
            elif current in _BEFORE_METHOD:
                name = "method"  # e.g. "3 H2O: Heavy-Hitter Oracle", a heading named after the method
            else:
                name = current
            if number:
                by_number[number] = name
            current = name
        add(name, head, _div_body(div))

    back = root.find(f".//{TEI}text/{TEI}back")
    for top in (back.findall(f"{TEI}div") if back is not None else []):
        if top.get("type") != "annex":  # skips references, acknowledgement, funding, availability
            continue
        for div in top.iter(f"{TEI}div"):
            if div is top:
                continue
            head_el = div.find(f"{TEI}head")
            add("appendix", _text(head_el) if head_el is not None else "", _div_body(div))

    tables = [
        t for fig in root.iter(f"{TEI}figure") if fig.get("type") == "table" and (t := _table_text(fig))
    ]

    sections = {name: "\n\n".join(chunks[name]) for name in CANONICAL if name in chunks}
    if "method" not in sections and "experiments" not in sections:
        full = "\n\n".join(text for name, text in sections.items() if name != "abstract")
        sections = {k: v for k, v in (("abstract", sections.get("abstract", "")), ("full_text", full)) if v}
    return ParsedPaper(paper_id=paper_id, sections=sections, tables=tables)


def fetch_tei(
    pdf_path: Path,
    *,
    client: Optional[httpx.Client] = None,
    grobid_url: Optional[str] = None,
    tei_dir: Optional[Path] = None,
) -> str:
    """POST the PDF to GROBID and return the TEI XML. Cached as ``<tei_dir>/<pdf stem>.xml``."""
    pdf_path = Path(pdf_path)
    cache = Path(tei_dir) / f"{pdf_path.stem}.xml" if tei_dir else None
    if cache is not None and cache.exists():
        return cache.read_text(encoding="utf-8")
    own_client = client is None
    client = client or httpx.Client(timeout=300)
    try:
        with pdf_path.open("rb") as fh:
            resp = client.post(
                f"{grobid_url or config.GROBID_URL}/api/processFulltextDocument",
                files={"input": (pdf_path.name, fh, "application/pdf")},
                data={"consolidateHeader": "0", "consolidateCitations": "0"},
            )
    finally:
        if own_client:
            client.close()
    resp.raise_for_status()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(resp.text, encoding="utf-8")
    return resp.text


def parse_pdf(
    paper_id: str,
    pdf_path: Path,
    *,
    client: Optional[httpx.Client] = None,
    grobid_url: Optional[str] = None,
    tei_dir: Optional[Path] = None,
) -> ParsedPaper:
    """POST {GROBID_URL}/api/processFulltextDocument, then map TEI <div> heads to section names."""
    tei = fetch_tei(pdf_path, client=client, grobid_url=grobid_url, tei_dir=tei_dir)
    return tei_to_parsed(paper_id, tei)


def from_abstract(meta: PaperMeta) -> ParsedPaper:
    """ParsedPaper for an ``abstract_only`` paper: the abstract is all the text we have."""
    sections = {"abstract": meta.abstract} if meta.abstract else {}
    return ParsedPaper(paper_id=meta.paper_id, sections=sections)


def parsed_path(paper_id: str, out_dir: Path = PARSED_DIR) -> Path:
    """File for one paper. ``:`` and ``/`` are replaced so the name is valid on Windows too."""
    return Path(out_dir) / f"{re.sub(r'[:/]', '_', paper_id)}.json"


def save_parsed(parsed: ParsedPaper, out_dir: Path = PARSED_DIR) -> Path:
    path = parsed_path(parsed.paper_id, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(parsed.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_parsed(paper_id: str, out_dir: Path = PARSED_DIR) -> ParsedPaper:
    return ParsedPaper(**json.loads(parsed_path(paper_id, out_dir).read_text(encoding="utf-8")))
