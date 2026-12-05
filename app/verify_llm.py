"""Verifier, LLM part (owner: Person C; C18). Design: docs/agent-design.md, stage 4.

The quote check (B's quote_check) proves a dataset is *mentioned*. It can't tell whether the
paper *ran experiments* on it or only cited it ("prior work evaluates on LongBench"). That
difference decides every cell of the coverage matrix, so a second, cheaper model (the "verify"
role, never the extractor's model in the final tier) reads each dataset's quote plus the
paper's experiment text and answers: used / cited_only / unclear.

Policy (no human step):
- cited_only -> the dataset is dropped from the record, with the model's reason logged
- unclear    -> kept with Item.confidence = "low", and listed in `flags`
- no verdict -> kept, unflagged (the model skipped it; the quote check already passed)
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.providers.base import LLMProvider
from app.schemas import Item, ParsedPaper, PaperRecord

EXPERIMENT_SECTIONS = ["experiments", "results", "method", "appendix", "full_text"]
MAX_CONTEXT_CHARS = 30_000


class DatasetVerdict(BaseModel):
    index: int = Field(description="number of the dataset in the list")
    verdict: Literal["used", "cited_only", "unclear"]
    reason: str = Field(default="", description="one short sentence")


class DatasetVerdicts(BaseModel):
    verdicts: list[DatasetVerdict]


SYSTEM = """You check one research paper's dataset list. For each numbered dataset you get the
sentence it was extracted from. Using that sentence and the paper's experiment text, answer:
- used: the paper's OWN experiments evaluate or train on it (it appears in their results, tables
  or setup)
- cited_only: it is only mentioned, e.g. as what other papers used or in related work
- unclear: the text does not let you decide
Answer every number once. Do not use outside knowledge about the paper."""


def experiment_text(paper: ParsedPaper, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    parts, total = [], 0
    for name in [s for s in EXPERIMENT_SECTIONS if s in paper.sections]:
        body = paper.sections[name][: max(0, max_chars - total)]
        if not body:
            break
        parts.append(f"## {name}\n{body}")
        total += len(body)
    return "\n\n".join(parts)


def build_prompt(paper: ParsedPaper, datasets: list[Item]) -> str:
    listing = "\n".join(f"[{i}] {d.value} (section {d.evidence.section}): \"{d.evidence.quote}\""
                        for i, d in enumerate(datasets))
    return f"Paper id: {paper.paper_id}\n\nDatasets:\n{listing}\n\nExperiment text:\n{experiment_text(paper)}"


def check_datasets(paper: ParsedPaper, record: PaperRecord, provider: LLMProvider
                   ) -> tuple[PaperRecord, list[dict], list[dict]]:
    """Returns (record with cited-only datasets removed, dropped, flags)."""
    if not record.datasets:
        return record, [], []
    answer, _usage = provider.extract(SYSTEM, build_prompt(paper, record.datasets), DatasetVerdicts,
                                      effort="low")
    verdicts = {v.index: v for v in answer.verdicts if 0 <= v.index < len(record.datasets)}
    kept, dropped, flags = [], [], []
    for i, d in enumerate(record.datasets):
        v = verdicts.get(i)
        entry = {"field": "datasets", "value": d.value, "quote": d.evidence.quote,
                 "reason": f"second model: {v.verdict}" + (f" ({v.reason})" if v and v.reason else "") if v else ""}
        if v and v.verdict == "cited_only":
            dropped.append(entry)
            continue
        if v and v.verdict == "unclear":
            flags.append(entry)
            d = d.model_copy(update={"confidence": "low"})
        kept.append(d)
    return record.model_copy(update={"datasets": kept}), dropped, flags
