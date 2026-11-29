"""Send a PDF to GROBID and turn the TEI XML into sections.

Owner: Person A. See docs/WORKFLOW.md.
"""
from pathlib import Path

from app.schemas import ParsedPaper


def parse_pdf(paper_id: str, pdf_path: Path) -> ParsedPaper:
    """POST {GROBID_URL}/api/processFulltextDocument, then map TEI <div> heads to section names."""
    raise NotImplementedError
