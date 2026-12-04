"""Facet extraction (owner: Person C). Design: docs/agent-design.md, stage 3b.

The schema agent (app/schema_agent.py) proposes the topic's comparison axes once, from abstracts.
This module fills them in for one paper at a time, from the paper's full text: for each facet, the
values that apply to this paper, each with an exact quote as evidence.

The LLM only proposes. Code then keeps what the paper and the schema support (`check`):
- unknown facet names are dropped
- category values must be one of the schema's allowed values (matched loosely: case, spaces,
  hyphens); anything else is dropped, so the comparison matrix keeps a closed vocabulary
- number values must contain a number; "32K" becomes 32768 for tokens, 32000 otherwise
- a single-valued facet (multi = false) keeps its first value
- every quote must appear in the paper text (B's quote_check, same rule as the verifier); the
  section is corrected to the one the quote was found in
Everything dropped is listed with a reason, so a run shows what the checks removed.

Types follow docs/schema-change-proposal.md (PaperFacets). Until B approves it they live here.
"""
from __future__ import annotations

import re
from itertools import product
from typing import Optional

from pydantic import BaseModel, Field

from app.extract.quote_check import is_grounded, quote_score
from app.providers.base import LLMProvider
from app.schema_agent import FacetSpec, TopicSchema, _snake
from app.schemas import Evidence, Item, ParsedPaper

# Sections worth reading for facets, in this order. Related work and appendices describe other
# papers or repeat numbers, and cost tokens; they are read only if nothing else was parsed.
READ_SECTIONS = ["abstract", "introduction", "method", "experiments", "results", "conclusion",
                 "limitations", "full_text"]
MAX_SECTION_CHARS = 20_000
MAX_PAPER_CHARS = 70_000


class FacetAnswer(BaseModel):
    name: str = Field(description="facet name, exactly as given in the schema")
    items: list[Item] = Field(default=[], description="values for this paper; empty if the paper does not say")


class FacetExtraction(BaseModel):
    """What the LLM returns for one paper."""
    facets: list[FacetAnswer]


class PaperFacets(BaseModel):
    """Checked facet values for one paper (docs/schema-change-proposal.md)."""
    paper_id: str
    facets: dict[str, list[Item]] = {}
    dropped: list[dict] = []          # {"facet", "value", "quote", "reason"}


SYSTEM = """You fill in a comparison table for one research paper.
You get the table's columns ("facets") and the text of the paper. For each facet, give the
values that apply to THIS paper's own method and experiments (not to papers it only cites).

Rules:
- category facets: use only the allowed values listed, spelled exactly as listed. Give several
  values only if the facet is marked multi.
- number facets: give the plain number in the facet's unit, e.g. 32768, not "32K tokens". If the
  paper reports several, give the largest one used in its own experiments.
- For every value, copy one exact sentence from the paper that shows it into evidence.quote
  (copy it character for character, do not paraphrase) and name its section.
- If the paper does not give information on a facet, return the facet with no items. Do not guess.
- Return every facet in the schema, by its exact name."""


def describe_facet(f: FacetSpec) -> str:
    kind = f.value_type + (f" ({f.unit})" if f.unit else "")
    line = f"- {f.name} [{kind}, {'multi' if f.multi else 'single value'}]: {f.description}"
    if f.value_type == "category" and f.allowed_values:
        line += "\n  allowed values: " + ", ".join(v.value for v in f.allowed_values)
    return line


def paper_text(paper: ParsedPaper, max_section: int = MAX_SECTION_CHARS,
               max_total: int = MAX_PAPER_CHARS) -> str:
    names = [s for s in READ_SECTIONS if s in paper.sections] or list(paper.sections)
    parts, total = [], 0
    for name in names:
        body = paper.sections[name][:max_section]
        body = body[: max(0, max_total - total)]
        if not body:
            break
        parts.append(f"## {name}\n{body}")
        total += len(body)
    return "\n\n".join(parts)


def build_prompt(schema: TopicSchema, paper: ParsedPaper) -> str:
    facets = "\n".join(describe_facet(f) for f in schema.facets)
    return (f"Topic: {schema.topic}\n\nFacets:\n{facets}\n\n"
            f"Paper id: {paper.paper_id}\n\n{paper_text(paper)}")


# ---------- checks ----------

_NUM = re.compile(r"(\d+(?:[.,]\d+)*)\s*([kKmM])?\b")


def parse_number(value: str, unit: Optional[str] = None) -> Optional[str]:
    """'32768' -> '32768', '32K' -> '32768' for tokens, '1.5M' -> '1500000'. None if no number."""
    m = _NUM.search(value.replace(" ", " "))
    if not m:
        return None
    num = float(m.group(1).replace(",", ""))
    base = 1024 if (unit or "").lower().startswith("token") else 1000
    num *= {"k": base, "m": base * base}.get((m.group(2) or "").lower(), 1)
    return str(int(num)) if num == int(num) else f"{num:g}"


def _key(s: str) -> str:
    return _snake(s).replace("_", "")


def best_section(quote: str, paper: ParsedPaper, claimed: str) -> str:
    if claimed in paper.sections and is_grounded(quote, paper.sections[claimed]):
        return claimed
    return max(paper.sections, key=lambda s: quote_score(quote, paper.sections[s]), default=claimed)


def check(answer: FacetExtraction, schema: TopicSchema, paper: ParsedPaper) -> PaperFacets:
    specs = {f.name: f for f in schema.facets}
    text = "\n\n".join(paper.sections.values())
    out: dict[str, list[Item]] = {name: [] for name in specs}
    dropped: list[dict] = []

    def drop(facet: str, item: Item, reason: str) -> None:
        dropped.append({"facet": facet, "value": item.value, "quote": item.evidence.quote, "reason": reason})

    for ans in answer.facets:
        name = _snake(ans.name)
        spec = specs.get(name)
        for item in ans.items:
            if spec is None:
                drop(ans.name, item, "facet not in the schema")
                continue
            value = item.value.strip()
            if spec.value_type == "category":
                allowed = {_key(v.value): v.value for v in spec.allowed_values}
                if _key(value) not in allowed:
                    drop(name, item, "not an allowed value")
                    continue
                value = allowed[_key(value)]
            elif spec.value_type == "number":
                number = parse_number(value, spec.unit)
                if number is None:
                    drop(name, item, "no number in the value")
                    continue
                value = number
            quote = item.evidence.quote.strip()
            if not quote:
                drop(name, item, "no quote")
                continue
            if not is_grounded(quote, text):
                drop(name, item, "quote not found in paper")
                continue
            if any(v.value == value for v in out[name]):
                continue                                 # same value twice: keep the first quote
            if out[name] and not spec.multi:
                drop(name, item, "single-valued facet already has a value")
                continue
            section = best_section(quote, paper, item.evidence.section)
            out[name].append(Item(value=value, evidence=Evidence(quote=quote, section=section)))
    return PaperFacets(paper_id=paper.paper_id, facets=out, dropped=dropped)


def extract_facets(paper: ParsedPaper, schema: TopicSchema, provider: LLMProvider) -> PaperFacets:
    if not schema.facets:
        return PaperFacets(paper_id=paper.paper_id, facets={})
    answer, _usage = provider.extract(SYSTEM, build_prompt(schema, paper), FacetExtraction)
    return check(answer, schema, paper)


# ---------- across papers: which combinations of facet values were studied ----------

def facet_matrix(papers: list[PaperFacets], row: str, col: str,
                 schema: Optional[TopicSchema] = None) -> dict[tuple[str, str], list[str]]:
    """{(row value, col value): paper ids}. With a schema, every allowed-value pair appears,
    so combinations nobody studied show up as empty cells (candidate structural gaps)."""
    cells: dict[tuple[str, str], list[str]] = {}
    if schema:
        specs = {f.name: f for f in schema.facets}
        for r, c in product(*(([v.value for v in specs[n].allowed_values]
                                if n in specs and specs[n].value_type == "category" else [])
                               for n in (row, col))):
            cells[(r, c)] = []
    for p in papers:
        for r, c in product({i.value for i in p.facets.get(row, [])}, {i.value for i in p.facets.get(col, [])}):
            cells.setdefault((r, c), []).append(p.paper_id)
    return {k: sorted(v) for k, v in cells.items()}


def coverage_by_facet(papers: list[PaperFacets]) -> dict[str, float]:
    """Share of papers with at least one checked value, per facet (how well each facet was filled)."""
    names = sorted({n for p in papers for n in p.facets})
    return {n: round(sum(1 for p in papers if p.facets.get(n)) / len(papers), 2) for n in names} if papers else {}
