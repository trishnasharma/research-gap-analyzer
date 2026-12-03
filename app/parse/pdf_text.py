"""Parse a PDF into sections with PyMuPDF alone: the fallback when GROBID is not available.

Owner: Person A. GROBID is the better parser; this one needs no Docker. Headings are lines
that look like "3 Method" / "4.1 Setup" / "A Proofs" (or a known unnumbered title such as
"Limitations") and are set in bold or in a larger size than the body text. Everything after
"References" is dropped until an appendix heading. Figure captions and table cells stay in the
text, so expect more noise than from GROBID. Section names are assigned by the same rules.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Optional

import pymupdf

from app.parse.grobid_client import assign_sections, canonical_section, sections_from_chunks
from app.schemas import ParsedPaper

_NUMBERED = re.compile(r"^((?:\d{1,2}|[IVX]{1,5}|[A-Z])(?:\.\d{1,2}){0,3})\.?\s+(\S.{1,90})$")
_REFERENCES = re.compile(r"^(references|bibliography)$", re.IGNORECASE)
_BOLD_FONT = re.compile(r"bold|black|heavy|medi|cmbx|sfbx|-bd|demi", re.IGNORECASE)
MAX_HEADING_CHARS = 100


# "3 Method", "4.1 Setup", "A. Proofs", "II. BACKGROUND": a digit, or a letter / numeral with a dot
_STARTS_NUMBERED = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|(?:[IVX]{1,5}|[A-Z])(?:\.\d{1,2}){0,3}\.)\s+\S")
_NUMBER_ONLY = re.compile(r"^(?:\d{1,2}|[IVX]{1,5}|[A-Z])(?:\.\d{1,2}){0,3}\.?$")


def _lines(pdf_path: Path) -> list[tuple[str, float, bool]]:
    """(text, font size, bold) for every horizontal line of text, in reading order.

    LaTeX sets a section number and its title as two separate pieces of text ("3" and
    "Method"), which PyMuPDF reports as two lines on one baseline; they are joined back here.
    """
    raw: list[tuple[str, float, bool, int, float]] = []  # text, size, bold, page, baseline y
    with pymupdf.open(pdf_path) as doc:
        for pno, page in enumerate(doc):
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    direction = line.get("dir", (1.0, 0.0))
                    if abs(direction[0] - 1.0) > 0.01 or abs(direction[1]) > 0.01:
                        continue  # rotated text, e.g. the arXiv stamp in the left margin
                    spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                    if not spans:
                        continue
                    text = re.sub(r"\s+", " ", "".join(s["text"] for s in line["spans"])).strip()
                    size = max(s["size"] for s in spans)
                    bold = all(bool(s.get("flags", 0) & 16) or bool(_BOLD_FONT.search(s.get("font", ""))) for s in spans)
                    raw.append((text, size, bold, pno, line["bbox"][3]))
    out: list[tuple[str, float, bool]] = []
    i = 0
    while i < len(raw):
        text, size, bold, pno, y = raw[i]
        if _NUMBER_ONLY.match(text) and i + 1 < len(raw):
            ntext, nsize, nbold, npno, ny = raw[i + 1]
            if npno == pno and abs(ny - y) < 3 and abs(nsize - size) < 0.6 and nbold == bold:
                out.append((f"{text} {ntext}", size, bold))
                i += 2
                continue
        out.append((text, size, bold))
        i += 1
    return out


def _heading(text: str, size: float, bold: bool, body_size: float, after_references: bool) -> Optional[tuple[str, str]]:
    """(number, title) if the line is a section heading, else None.

    A lettered or Roman number only counts with a dot after it ("A. Setup", "II. BACKGROUND")
    until the references have been passed: otherwise a bold title such as "A Survey of ..."
    would read as appendix A.
    """
    if len(text) > MAX_HEADING_CHARS or not (bold or size >= body_size + 0.8):
        return None
    match = _NUMBERED.match(text)
    # a title needs two letters ("4 D2O" is a heading; "4 0.71" in a table is not)
    if match and not text.endswith((".", ",", ";", ":")) and len(re.findall(r"[A-Za-z]", match.group(2))) >= 2:
        number = match.group(1)
        dotted = text[len(number):len(number) + 1] == "."
        if number[0].isdigit() or dotted or after_references:
            return number, match.group(2).strip()
    if len(text) <= 40 and (text.lower() == "abstract" or _REFERENCES.match(text) or canonical_section(text)):
        if text[:1].isupper() and not text.endswith((".", ",")) and len(text.split()) <= 5:
            return "", text
    return None


def _join_wrapped_headings(lines: list[tuple[str, float, bool]], body_size: float) -> list[tuple[str, float, bool]]:
    """A heading too long for its column wraps onto more lines; put it back on one.

    Lines are joined onto a numbered heading while they share its bold, larger-than-body style
    and do not start a numbered heading of their own.
    """
    out: list[tuple[str, float, bool]] = []
    for text, size, bold in lines:
        if out:
            ptext, psize, pbold = out[-1]
            same_style = bold and pbold and abs(size - psize) < 0.3 and size >= body_size + 0.8
            if same_style and _STARTS_NUMBERED.match(ptext) and not _NUMBERED.match(text) and not _NUMBER_ONLY.match(text) \
                    and len(ptext) + len(text) < MAX_HEADING_CHARS:
                joined = ptext[:-1] + text if ptext.endswith("-") and text[:1].islower() else f"{ptext} {text}"
                out[-1] = (joined, psize, pbold)
                continue
        out.append((text, size, bold))
    return out


def _join(lines: list[str]) -> str:
    """Lines -> one paragraph, undoing end-of-line hyphenation ("compres-" + "sion")."""
    text = ""
    for line in lines:
        if text.endswith("-") and line[:1].islower():
            text = text[:-1] + line
        else:
            text = f"{text} {line}" if text else line
    return text


def parse_pdf(paper_id: str, pdf_path: Path) -> ParsedPaper:
    """PDF -> ParsedPaper without GROBID. Falls back to ``full_text`` when headings are not found."""
    lines = _lines(Path(pdf_path))
    sizes = Counter()
    for text, size, _bold in lines:
        sizes[round(size, 1)] += len(text)
    body_size = sizes.most_common(1)[0][0] if sizes else 10.0
    lines = _join_wrapped_headings(lines, body_size)

    # split into (number, heading, [body lines]); text before the first heading is front matter
    parts: list[tuple[str, str, list[str]]] = [("", "", [])]
    after_references = False
    for text, size, bold in lines:
        if re.fullmatch(r"\d{1,3}", text):
            continue  # page numbers
        found = _heading(text, size, bold, body_size, after_references)
        if found:
            after_references = after_references or bool(_REFERENCES.match(found[1]))
            parts.append((found[0], found[1], []))
        else:
            parts[-1][2].append(text)

    chunks: dict[str, list[str]] = {}
    kept: list[tuple[str, str, list[str]]] = []
    in_references = False
    for number, head, body in parts[1:]:
        if _REFERENCES.match(head):
            in_references = True
            continue
        if in_references:
            is_appendix = bool(re.fullmatch(r"[A-Z](\.\d+)*", number)) or canonical_section(head) == "appendix"
            if not is_appendix:
                continue
            in_references = False
        if head.lower() == "abstract":
            chunks["abstract"] = [_join(body)]
            continue
        kept.append((number, head, body))

    names = assign_sections([(number, head) for number, head, _ in kept])
    for (number, head, body), name in zip(kept, names):
        text = "\n".join(x for x in (head, _join(body)) if x)
        if text:
            chunks.setdefault(name, []).append(text)

    sections = sections_from_chunks(chunks)
    if len(kept) < 2:
        # no usable headings at all: keep everything, including the front matter
        everything = _join([t for t, _s, _b in lines if not re.fullmatch(r"\d{1,3}", t)])
        sections = {k: v for k, v in (("abstract", sections.get("abstract", "")), ("full_text", everything)) if v}
    return ParsedPaper(paper_id=paper_id, sections=sections)
