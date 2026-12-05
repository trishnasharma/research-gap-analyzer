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

PROMPT_VERSION = "gapcard-v2"   # v2: candidate types explained, ranked cells, grouped limitations (docs/notes/gap-cards.md)
SYSTEM = (
    "You write ONE research-gap card about a corpus of papers, using ONLY the numbered evidence supplied.\n"
    "The candidate line says what kind of gap it is:\n"
    "- structural: no paper in this corpus reports the METHOD together with the BENCHMARK (or other column). "
    "The quotes show that the method is used in some papers and the benchmark in others. The absence itself was "
    "computed from the whole corpus, so no quote can show it: do NOT refuse because the quotes don't show the "
    "missing evaluation. Write the claim as \"In this corpus, no paper evaluates <method> on <benchmark>\", and say "
    "why it matters only as far as the evidence supports. Return claim=null if the pairing makes no sense (e.g. the "
    "column is a training corpus, or a task unrelated to what the method does) or if the quotes don't actually show "
    "the method or the benchmark.\n"
    "- stated: several papers state a similar limitation or future direction. The claim is the shared open problem.\n"
    "- architecture: no paper in this corpus combines the KV technique family with the base model.\n"
    "Return claim (one sentence), feasibility (one sentence: are the benchmark, code and models available, rough "
    "compute), and evidence_idx (indexes of the evidence items your claim relies on, at least one). Never add facts "
    "that are not in the evidence, and never claim more than \"in this corpus\"."
)


class LimitationGroup(BaseModel):
    label: str
    item_ids: list[int]


class LimitationGroups(BaseModel):
    groups: list[LimitationGroup]


GROUP_SYSTEM = (
    "Group the numbered limitations / future-work statements from different papers that describe the SAME open "
    "problem (same missing capability, setting or evaluation), even when worded differently. Do not group items "
    "that only share a topic word. Only return groups with items from at least two different papers. Give each "
    "group a short label naming the shared problem. Use the ids shown; an id can be in one group only."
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


def candidates_from_cells(cells: list[CoverageCell], records: list[PaperRecord], limit: int = 15,
                          per_row: int = 2, per_col: int = 3) -> list[dict]:
    """Empty cells ranked by how much the corpus uses both sides (papers with the method x papers with the
    column), so "H2O (9 papers) never on RULER (5 papers)" comes before a pair seen in 2 papers each. At most
    per_row candidates per method and per_col per column, so one popular row doesn't take every slot."""
    by_id = {r.paper_id: r for r in records}
    row_p: dict[str, list[str]] = {}
    col_p: dict[str, list[str]] = {}
    for c in cells:
        row_p.setdefault(c.method, []).extend(p for p in c.paper_ids if p not in row_p.get(c.method, []))
        col_p.setdefault(c.dataset, []).extend(p for p in c.paper_ids if p not in col_p.get(c.dataset, []))
    empties = sorted(meaningful_empty_cells(cells),  # retrieval_miss / closed_later are not gaps, so excluded
                     key=lambda c: (c.status != CellStatus.confirmed_empty,
                                    -len(row_p[c.method]) * len(col_p[c.dataset]), c.method, c.dataset))
    cands, n_row, n_col = [], {}, {}
    for c in empties:
        if n_row.get(c.method, 0) >= per_row or n_col.get(c.dataset, 0) >= per_col:
            continue
        ev = []
        for pid in row_p[c.method][:2]:
            q = _quote_for(by_id[pid], c.method)
            if q:
                ev.append(EvidenceRef(paper_id=pid, quote=q))
        for pid in col_p[c.dataset][:2]:
            q = _quote_for(by_id[pid], c.dataset)
            if q:
                ev.append(EvidenceRef(paper_id=pid, quote=q))
        if not ev:
            continue
        n_row[c.method] = n_row.get(c.method, 0) + 1
        n_col[c.dataset] = n_col.get(c.dataset, 0) + 1
        cands.append({"type": "structural", "cells": [(c.method, c.dataset)], "evidence": ev,
                      "status": "confirmed_empty" if c.status == CellStatus.confirmed_empty else "unverified",
                      "hint": (f"No paper in the corpus reports '{c.method}' ({len(row_p[c.method])} papers use it) "
                               f"together with '{c.dataset}' ({len(col_p[c.dataset])} papers use it).")})
        if len(cands) >= limit:
            break
    return cands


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


def candidates_from_limitations_llm(records: list[PaperRecord], provider: LLMProvider, min_papers: int = 2,
                                    limit: int = 8, max_items: int = 250) -> list[dict]:
    """Group limitations / future work by meaning (one LLM call over all of them). Word overlap misses
    paraphrases ("only tested up to 32K tokens" vs "longer contexts remain unexplored"), so the lexical
    version found no groups on the 50-paper run. Groups need items from >= min_papers different papers."""
    items = [(r.paper_id, i) for r in records for i in r.limitations + r.future_work][:max_items]
    if len({p for p, _ in items}) < min_papers:
        return []
    listing = "\n".join(f"[{n}] ({pid}) {it.value[:300]}" for n, (pid, it) in enumerate(items))
    answer, _usage = provider.extract(GROUP_SYSTEM, listing, LimitationGroups, effort="low")
    cands, used = [], set()
    for g in answer.groups:
        members = [n for n in dict.fromkeys(g.item_ids) if 0 <= n < len(items) and n not in used]
        if len({items[n][0] for n in members}) < min_papers:
            continue
        used.update(members)
        cands.append({"type": "stated", "cells": [], "status": "stated",
                      "evidence": [EvidenceRef(paper_id=items[n][0], quote=items[n][1].evidence.quote)
                                   for n in members[:6]],
                      "hint": f"Several papers ({len({items[n][0] for n in members})}) state a similar limitation: {g.label}"})
    cands.sort(key=lambda d: -len({e.paper_id for e in d["evidence"]}))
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
    try:
        stated = candidates_from_limitations_llm(records, provider)
    except (NotImplementedError, LookupError):        # offline replay provider: lexical grouping
        stated = candidates_from_limitations(records)
    # Interleave the three kinds (cell, stated limitation, architecture) so max_cards isn't filled by cell
    # candidates alone; each list is already ranked best first.
    lists = [candidates_from_cells(cells, records), stated, candidates_from_architecture(records, graphs or [])]
    cands = [c for group in zip(*[lst + [None] * (max(map(len, lists)) - len(lst)) for lst in lists])
             for c in group if c is not None]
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
