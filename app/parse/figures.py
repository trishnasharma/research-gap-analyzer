"""Extract figure images (for the architecture pass) with PyMuPDF.

Owner: Person A. See docs/WORKFLOW.md.
"""
from pathlib import Path


def extract_figures(pdf_path: Path, out_dir: Path) -> list[Path]:
    raise NotImplementedError
