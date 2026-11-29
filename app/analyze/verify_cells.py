"""Re-search every empty coverage cell and label it.

Owner: Person A. See docs/WORKFLOW.md.
"""
from app.schemas import CoverageCell


def verify(cell: CoverageCell, aliases: dict[str, list[str]]) -> CoverageCell:
    """Targeted Semantic Scholar/OpenAlex query with aliases ->
    confirmed_empty | retrieval_miss | closed_later."""
    raise NotImplementedError
