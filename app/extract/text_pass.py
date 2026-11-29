"""Pass 1: LLM reads one paper and returns a PaperExtraction (structured JSON).

Owner: Person B. See docs/WORKFLOW.md.
"""
from app.providers.base import LLMProvider
from app.schemas import ParsedPaper, PaperExtraction, PaperRecord

SYSTEM = (
    "You extract structured facts from one research paper. "
    "Only include items the paper states. For every item, copy an exact supporting sentence "
    "into evidence.quote and name its section."
)


def run(paper: ParsedPaper, provider: LLMProvider) -> PaperRecord:
    text = "\n\n".join(f"## {name}\n{body}" for name, body in paper.sections.items())
    extraction, _usage = provider.extract(SYSTEM, text, PaperExtraction)
    # TODO(B): save _usage + output to the extractions table (extract-once cache)
    return PaperRecord(paper_id=paper.paper_id, **extraction.model_dump())
