"""Download PDFs from arXiv (wait 3 seconds between calls).

Owner: Person A. See docs/WORKFLOW.md.
"""
from pathlib import Path


def download_pdf(arxiv_id: str, out_dir: Path) -> Path:
    raise NotImplementedError
