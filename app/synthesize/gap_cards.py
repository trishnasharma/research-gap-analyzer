"""LLM over coverage + records -> ranked GapCards with cited evidence.

Owner: Person B. See docs/WORKFLOW.md.
"""
from app.schemas import CoverageCell, GapCard, PaperRecord


def generate(records: list[PaperRecord], cells: list[CoverageCell], provider) -> list[GapCard]:
    raise NotImplementedError
