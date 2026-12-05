"""LLM over coverage + records -> ranked GapCards with cited evidence.

Owner: Person B. See docs/WORKFLOW.md.
Candidates: (a) empty cells, (b) clusters of similar limitations / future work, (c) untried technique-family x base-model
combinations. The LLM only writes the claim from QUOTES WE SUPPLY; it must cite evidence indexes, and a card with no
valid citation is refused. Confidence comes from rules, not from the LLM.
"""
import re
from typing import Optional

from pydantic import BaseModel

from app.schemas import (ArchitectureGraph, CellStatus, CoverageCell, EvidenceRef, GapCard, Item, PaperRecord)
from app.analyze.coverage import meaningful_empty_cells
from app.providers.base import LLMProvider

PROMPT_VERSION = "gapcard-v1"
SYSTEM = (
    "You write ONE research-gap card using ONLY the numbered evidence supplied. "
    "Return claim (one sentence), feasibility (one sentence: are the benchmark, code and models available, "
    "rough compute), and evidence_idx (indexes of the evidence items your claim relies on, at least one). "
    "If the evidence is thin or does not support a real gap, return claim=null. Never add facts not in the evidence."
)


class GapDraft(BaseModel):
    claim: Optional[str] = None
    feasibility: Optional[str] = None
    evidence_idx: list[int] = []


def rule_confidence(n_papers: int, status: str) -> float:
    """How many papers back the claim, and whether the empty cell was verified."""
    base = min(0.5, 0.15 * n_papers)
    bonus = {"confirmed_empty": 0.4, "unverified": 0.0, "stated": 0.2}.get(status, 0.0)
    return round(min(0.95, 0.1 + base + bonus), 2)


def _quote_for(rec: PaperRecord, value: str) -> Optional[str]:
    pool: list[Item] = rec.methods + rec.datasets + (rec.kv.base_models if rec.kv else [])
    return next((i.evidence.quote for i in pool if i.value == value), None)


def candidates_from_cells(cells: list[CoverageCell], records: list[PaperRecord], limit: int = 12) -> list[dict]:
    by_id = {r.paper_id: r for r in records}
    row_p: dict[str, list[str]] = {}
    col_p: dict[str, list[str]] = {}
    for c in cells:
        row_p.setdefault(c.method, []).extend(p for p in c.paper_ids if p not in row_p.get(c.method, []))
        col_p.setdefault(c.dataset, []).extend(p for p in c.paper_ids if p not in col_p.get(c.dataset, []))
    cands = []
    for c in meaningful_empty_cells(cells):  # retrieval_miss / closed_later are not gaps, so excluded
        ev = []
        for pid in row_p[c.method][:2]:
            q = _quote_for(by_id[pid], c.method)
            if q:
                ev.append(EvidenceRef(paper_id=pid, quote=q))
        for pid in col_p[c.dataset][:2]:
            q = _quote_for(by_id[pid], c.dataset)
            if q:
                ev.append(EvidenceRef(paper_id=pid, quote=q))
        if ev:
            cands.append({"type": "structural", "cells": [(c.method, c.dataset)], "evidence": ev,
                          "status": "confirmed_empty" if c.status == CellStatus.confirmed_empty else "unverified",
                          "hint": f"No paper in the corpus reports '{c.method}' together with '{c.dataset}'."})
    cands.sort(key=lambda d: -len(d["evidence"]))
    return cands[:limit]


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", s.lower()))


def candidates_from_limitations(records: list[PaperRecord], min_papers: int = 2, jaccard: float = 0.35,
                                limit: int = 8) -> list[dict]:
    """Greedy lexical clustering of limitations/future work across DIFFERENT papers.
    Known weakness (put it in 'what went wrong'): it can merge two distinct limitations."""
    items = [(r.paper_id, i) for r in records for i in r.limitations + r.future_work]
    clusters: list[list[tuple[str, Item]]] = []
    for pid, it in items:
        t = _tokens(it.value)
        for cl in clusters:
            u = _tokens(cl[0][1].value)
            if t and u and len(t & u) / len(t | u) >= jaccard:
                cl.append((pid, it))
                break
        else:
            clusters.append([(pid, it)])
    cands = []
    for cl in clusters:
        if len({p for p, _ in cl}) >= min_papers:
            cands.append({"type": "stated", "cells": [], "status": "stated",
                          "evidence": [EvidenceRef(paper_id=p, quote=i.evidence.quote) for p, i in cl],
                          "hint": f"Several papers state a similar limitation: {cl[0][1].value}"})
    cands.sort(key=lambda d: -len(d["evidence"]))
    return cands[:limit]


def candidates_from_architecture(records: list[PaperRecord], graphs: list[ArchitectureGraph], limit: int = 5) -> list[dict]:
    """Untried (KV technique family x base model) pairs."""
    by_id = {r.paper_id: r for r in records}
    tried: set[tuple[str, str]] = set()
    fams: set[str] = set()
    bases: set[str] = set()
    for r in records:
        if not r.kv:
            continue
        for f in r.kv.technique_family:
            fams.add(f)
            for b in r.kv.base_models:
                bases.add(b.value)
                tried.add((f, b.value))
    cands = []
    for f in sorted(fams):
        for b in sorted(bases):
            if (f, b) in tried:
                continue
            ev = []
            for r in records:
                if r.kv and (f in r.kv.technique_family):
                    q = next((m.evidence.quote for m in r.methods), None)
                    if q:
                        ev.append(EvidenceRef(paper_id=r.paper_id, quote=q))
                        break
            for r in records:
                if r.kv and any(bm.value == b for bm in r.kv.base_models):
                    ev.append(EvidenceRef(paper_id=r.paper_id, quote=next(bm.evidence.quote for bm in r.kv.base_models if bm.value == b)))
                    break
            if len(ev) == 2:
                cands.append({"type": "architecture", "cells": [(f, b)], "evidence": ev, "status": "unverified",
                              "hint": f"No paper combines '{f}' KV compression with base model '{b}'."})
    return cands[:limit]


def _known_quotes(records: list[PaperRecord]) -> set[tuple[str, str]]:
    out = set()
    for r in records:
        items = (r.methods + r.datasets + r.tasks + r.metrics + r.results + r.limitations + r.future_work
                 + (r.kv.base_models if r.kv else []) + ([r.research_question] if r.research_question else []))
        out |= {(r.paper_id, i.evidence.quote) for i in items}
    return out


def make_card(cand: dict, records: list[PaperRecord], provider: LLMProvider, idx: int,
              known: Optional[set] = None, effort: str = "high") -> Optional[GapCard]:
    known = known if known is not None else _known_quotes(records)
    ev = [e for e in cand["evidence"] if (e.paper_id, e.quote) in known]  # every quote must exist in a record
    if not ev:
        return None
    listing = "\n".join(f"[{i}] ({e.paper_id}) \"{e.quote}\"" for i, e in enumerate(ev))
    draft, usage = provider.extract(SYSTEM, f"Candidate ({cand['type']}): {cand['hint']}\n\nEVIDENCE:\n{listing}",
                                    GapDraft, effort=effort)
    chosen = [ev[i] for i in dict.fromkeys(draft.evidence_idx) if 0 <= i < len(ev)]
    if not draft.claim or not chosen:
        return None  # refuse: thin evidence, or no valid citation
    n_papers = len({e.paper_id for e in chosen})
    return GapCard(gap_id=f"gap-{idx:02d}", claim=draft.claim, gap_type=cand["type"], evidence=chosen,
                   confidence=rule_confidence(n_papers, cand["status"]), feasibility=draft.feasibility,
                   cells=cand["cells"], verification=cand["status"], model=usage.model,
                   prompt_version=PROMPT_VERSION)


def generate(records: list[PaperRecord], cells: list[CoverageCell], provider: LLMProvider,
             graphs: Optional[list[ArchitectureGraph]] = None, max_cards: int = 15) -> list[GapCard]:
    cands = (candidates_from_cells(cells, records) + candidates_from_limitations(records)
             + candidates_from_architecture(records, graphs or []))
    known = _known_quotes(records)
    cards: list[GapCard] = []
    for cand in cands:
        card = make_card(cand, records, provider, len(cards) + 1, known)
        if card:
            cards.append(card)
        if len(cards) >= max_cards:
            break
    if len(cards) < 8:
        print(f"[gap_cards] {len(cards)} cards (target 8-15): corpus small or evidence thin")
    return sorted(cards, key=lambda c: -c.confidence)
