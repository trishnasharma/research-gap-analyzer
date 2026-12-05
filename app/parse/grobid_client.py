"""Send a PDF to GROBID and turn the TEI XML into sections.

Owner: Person A. See docs/WORKFLOW.md.

Section names are canonical: abstract, introduction, related_work, method, experiments,
results, limitations, conclusion, appendix (plus ``other`` for anything left over).
Acknowledgements, ethics and impact statements are dropped.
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
# Future Work" is limitations, "Conclusion and Future Work" is conclusion, "Problem Setup" is
# method rather than experiments.
KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("appendix", ("appendix", "supplementary", "supplemental")),
    ("skip", ("acknowledg", "ethic", "broader impact", "impact statement", "reproducibility", "author contribution")),
    ("limitations", ("limitation",)),
    ("conclusion", ("conclusion", "concluding")),
    ("limitations", ("future work", "future direction")),
    ("introduction", ("introduction",)),
    ("related_work", ("related work", "prior work", "literature", "background", "preliminar")),
    ("method", ("problem formulation", "problem setup", "problem statement", "problem definition")),
    ("experiments", ("experiment", "evaluation", "empirical", "setup", "implementation detail", "benchmark")),
    ("results", ("result", "analysis", "ablation", "discussion", "finding")),
    ("method", ("method", "approach", "proposed", "framework", "algorithm", "design", "architecture")),
]
_BEFORE_METHOD = (None, "introduction", "related_work")
# A heading below the top level stays with its parent section unless it is one of these.
# "skip" (acknowledgements, ethics statements, ...) is not part of CANONICAL, so it is dropped.
_SUB_OVERRIDES = ("limitations", "conclusion", "appendix", "skip")
_ROMAN = {"I": 1, "V": 5, "X": 10}
_NUMBER_IN_TEXT = re.compile(r"^((?:\d{1,2}|[IVX]{1,5}|[A-Z])(?:\.\d{1,2}){0,3})\.?\s+(?=\S)")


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


def _roman(number: str) -> Optional[int]:
    """Value of a Roman numeral up to 39 ("IV" -> 4), or None if it is not one."""
    if not re.fullmatch(r"X{0,3}(IX|IV|V?I{0,3})", number) or not number:
        return None
    total = 0
    for ch, nxt in zip(number, number[1:] + " "):
        value = _ROMAN[ch]
        total += -value if nxt in _ROMAN and _ROMAN[nxt] > value else value
    return total


def split_number(head: str, number: str = "") -> tuple[str, str]:
    """(section number, heading text). Takes the number from the text when GROBID left it there."""
    number = number.strip(". ")
    if not number:
        match = _NUMBER_IN_TEXT.match(head)
        if match:
            number, head = match.group(1), head[match.end():]
    return number, head.strip()


def assign_sections(headings: list[tuple[str, str]]) -> list[str]:
    """Canonical section name for each (number, heading text), in document order.

    Top-level headings are matched by keyword; one that matches nothing right after the
    introduction or related work is the method section (papers name it after the method).
    Subsections, and unnumbered headings inside a numbered paper, stay with their parent.
    Lettered sections ("A", "B.2") are appendices. IEEE-style papers number sections I, II, III
    with lettered subsections, which is detected from the first numbers and handled the same way.
    """
    numbers = [n for n, _ in headings if n]
    tops = [n for n in numbers if "." not in n]
    roman = len(tops) >= 2 and tops[0] == "I" and tops[1] == "II"
    numbered_doc = bool(numbers)
    names: list[str] = []
    current: Optional[str] = None
    by_number: dict[str, str] = {}
    last_roman = 0

    for number, head in headings:
        matched = canonical_section(head) if head else None
        top_key = number.split(".")[0]
        if roman:
            value = _roman(number)
            if value is not None and (value == last_roman + 1 or len(number) > 1):
                kind, last_roman = "top", value
            else:
                kind = "sub" if number else "unnumbered"
        elif re.fullmatch(r"\d+", number):
            kind = "top"
        elif re.fullmatch(r"\d+(\.\d+)+", number):
            kind = "sub"
        elif re.fullmatch(r"[A-Z](\.\d+)*", number):
            kind = "appendix"
        else:
            kind = "unnumbered"
        if kind == "unnumbered":
            kind = "sub" if numbered_doc else "top"

        if kind == "appendix":
            name = current = "appendix"
        elif kind == "sub":
            parent = by_number.get(top_key) if "." in number else current
            name = matched if matched in _SUB_OVERRIDES else (parent or current or matched or "other")
            if matched in _SUB_OVERRIDES and not number:
                current = name  # an unnumbered "Limitations" / "Acknowledgements" ends the previous section
        else:
            if matched == "results" and current in _BEFORE_METHOD:
                # "3 Analysis of the Attention Distributions" straight after the background:
                # results cannot come before a method, so this is the paper's method section
                name = "method"
            elif matched:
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
        names.append(name)
    return names


def sections_from_chunks(chunks: dict[str, list[str]]) -> dict[str, str]:
    """Join chunks per section, in canonical order. No method and no experiments -> full_text."""
    sections = {name: "\n\n".join(chunks[name]) for name in CANONICAL if chunks.get(name)}
    if "method" not in sections and "experiments" not in sections:
        full = "\n\n".join(text for name, text in sections.items() if name != "abstract")
        sections = {k: v for k, v in (("abstract", sections.get("abstract", "")), ("full_text", full)) if v}
    return sections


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

    body = root.find(f".//{TEI}text/{TEI}body")
    divs = list(body.iter(f"{TEI}div")) if body is not None else []
    headings = []
    for div in divs:
        head_el = div.find(f"{TEI}head")
        head = _text(head_el) if head_el is not None else ""
        headings.append(split_number(head, (head_el.get("n") or "") if head_el is not None else ""))
    for div, (number, head), name in zip(divs, headings, assign_sections(headings)):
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
    return ParsedPaper(paper_id=paper_id, sections=sections_from_chunks(chunks), tables=tables)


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
