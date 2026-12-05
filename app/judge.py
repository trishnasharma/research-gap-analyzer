"""Judge (owner: Person C; C19). Design: docs/agent-design.md, stage 9.

Checks each gap card against the quotes it cites, with a model that did not write the cards
(the "judge" role: Sonnet in dev, Opus in final; never the synthesizer's model). The judge sees
only the claim and its quotes, not the papers: the question is whether the card says more than
its evidence shows.

Before the LLM: code checks every cited quote really occurs in that paper's text. A card with
no remaining quote is dropped without a call.

Policy (no human step):
- supported   -> kept as is
- partly      -> kept, confidence halved, `verification` gets "+judge:partly"
- unsupported -> dropped, logged in the judge report with the judge's reason
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.extract.quote_check import is_grounded
from app.providers.base import LLMProvider
from app.schemas import GapCard, ParsedPaper


class JudgeVerdict(BaseModel):
    verdict: Literal["supported", "partly", "unsupported"]
    unsupported_parts: list[str] = Field(default=[], description="phrases of the claim no quote backs")
    reason: str = Field(default="", description="one or two sentences")


SYSTEM = """You check whether a research-gap claim is supported by the quotes given as its evidence.
Use only the quotes, not outside knowledge.
- supported: every part of the claim follows from the quotes. A gap claim ("no paper tests X on Y")
  counts as supported when the quotes show the parts (X is studied, Y is used) and the claim does
  not add details the quotes don't state.
- partly: the core is backed, but the claim adds specifics (numbers, models, causes) no quote states.
- unsupported: the quotes do not back the claim, or contradict it.
List the unsupported phrases, and give a short reason."""


def build_prompt(card: GapCard) -> str:
    quotes = "\n".join(f"[{i}] ({e.paper_id}) \"{e.quote}\"" for i, e in enumerate(card.evidence))
    return f"Claim ({card.gap_type}): {card.claim}\n\nEvidence:\n{quotes}"


def judge_card(card: GapCard, provider: LLMProvider,
               papers: Optional[dict[str, ParsedPaper]] = None) -> tuple[Optional[GapCard], dict]:
    """Returns (card to keep or None, report row)."""
    row = {"gap_id": card.gap_id, "claim": card.claim}
    evidence = card.evidence
    if papers is not None:
        text = {pid: "\n\n".join(p.sections.values()) for pid, p in papers.items()}
        evidence = [e for e in card.evidence if e.paper_id in text and is_grounded(e.quote, text[e.paper_id])]
        if len(evidence) < len(card.evidence):
            row["quotes_removed"] = len(card.evidence) - len(evidence)
    if not evidence:
        return None, {**row, "verdict": "unsupported", "reason": "no cited quote found in its paper"}
    card = card.model_copy(update={"evidence": evidence})
    v, _usage = provider.extract(SYSTEM, build_prompt(card), JudgeVerdict, effort="medium")
    row.update(verdict=v.verdict, reason=v.reason, unsupported_parts=v.unsupported_parts)
    if v.verdict == "unsupported":
        return None, row
    if v.verdict == "partly":
        card = card.model_copy(update={"confidence": round(card.confidence / 2, 2),
                                       "verification": f"{card.verification}+judge:partly"})
    return card, row


def judge_all(cards: list[GapCard], provider: LLMProvider,
              papers: Optional[dict[str, ParsedPaper]] = None) -> tuple[list[GapCard], list[dict]]:
    kept, report = [], []
    for card in cards:
        c, row = judge_card(card, provider, papers)
        report.append(row)
        if c:
            kept.append(c)
    return kept, report


def agreement(report: list[dict], human: dict[str, str]) -> dict:
    """Judge vs human labels {gap_id: verdict}. Accuracy and Cohen's kappa over the shared ids
    (for the report: 'judge vs human agreement on N claims')."""
    ids = [r["gap_id"] for r in report if r["gap_id"] in human]
    if not ids:
        return {"n": 0, "accuracy": None, "kappa": None}
    judge = {r["gap_id"]: r["verdict"] for r in report}
    pairs = [(judge[i], human[i]) for i in ids]
    acc = sum(a == b for a, b in pairs) / len(pairs)
    labels = {x for p in pairs for x in p}
    pe = sum((sum(a == l for a, _ in pairs) / len(pairs)) * (sum(b == l for _, b in pairs) / len(pairs))
             for l in labels)
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": len(pairs), "accuracy": round(acc, 3), "kappa": round(kappa, 3)}
