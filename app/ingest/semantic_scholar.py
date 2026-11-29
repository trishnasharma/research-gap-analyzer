"""Search Semantic Scholar and fetch metadata, abstracts, citations and PDF links.

Owner: Person A. See docs/WORKFLOW.md.
"""
from app.schemas import PaperMeta


def search(topic: str, limit: int = 50) -> list[PaperMeta]:
    """GET /graph/v1/paper/search (100 per page). Respect ~1 req/s with an API key."""
    raise NotImplementedError


def fetch_batch(paper_ids: list[str]) -> list[PaperMeta]:
    """POST /graph/v1/paper/batch (up to 500 ids per call)."""
    raise NotImplementedError
