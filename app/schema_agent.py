"""Stage 2, schema agent (owner: Person C). Design: docs/agent-design.md.

Reads the abstracts of every paper in the set and proposes the comparison axes ("facets") for this
topic, e.g. for KV cache: technique family, granularity, max context tested. Nobody writes the
topic schema by hand, which is what makes the pipeline topic-agnostic.

The LLM only proposes. Code then checks every proposal against the input (`validate`):
- facet names must not repeat the fixed PaperRecord fields (methods, datasets, ...)
- every paper id it cites must be a real paper in the set
- a category value with no supporting paper is dropped; a facet left with < 2 values or < 2
  supporting papers is dropped (it can't split the set, so it can't show a gap)
With --schema-samples N the agent is asked N times and only facets proposed in most samples are
kept (`consensus`), which replaces a human sanity check of the schema.

The facet types (FacetSpec, FacetValue, TopicSchema) live in app/schemas.py (schema 1.1).
"""
from __future__ import annotations

import re
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, Field

from app.providers.base import LLMProvider
from app.schemas import FacetSpec, FacetValue, TopicSchema  # noqa: F401 (re-exported)

RESERVED = {"research_question", "methods", "datasets", "tasks", "metrics", "results",
            "limitations", "future_work", "paper_id", "abstract_only"}
MAX_FACETS = 8
MAX_ABSTRACT_CHARS = 1500


class ProposedSchema(BaseModel):
    """What the LLM returns."""
    facets: list[FacetSpec]
    notes: str = Field(default="", description="anything the extractor should know")


SYSTEM = """You design the comparison schema for a literature analysis.
You get a research topic and the abstracts of every paper in the set. Propose the dimensions
("facets") along which these papers differ, so that a table of papers x facet values shows
which combinations have been studied and which have not.

Rules:
- Propose 4 to 8 facets. Prefer facets that split the papers into groups. A facet that every
  paper shares, or that only one paper mentions, cannot reveal a gap.
- Do not propose facets for what is already extracted from every paper: research_question,
  methods, datasets, tasks, metrics, results, limitations, future_work.
- name is snake_case. value_type is "category" when the facet has a small set of kinds (give
  2 to 10 allowed_values), "number" for a quantity (give the unit), and "text" only if neither fits.
- For every allowed value, list the paper_ids whose abstract shows that value. For every facet,
  list the paper_ids whose abstract gives information on it. Use only paper ids from the input.
- Base every facet and value on the abstracts. Do not add values that no abstract supports."""


def _snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_prompt(topic: str, abstracts: dict[str, str], max_chars: int = MAX_ABSTRACT_CHARS,
                 seed_axes: Sequence[str] = ()) -> str:
    parts = [f"Topic: {topic}", f"Papers: {len(abstracts)}", ""]
    if seed_axes:
        parts[2:2] = ["Suggested starting axes (a hint only: keep, rename, split, merge or drop them, and add "
                      "others, according to what the abstracts support):",
                      *[f"- {a}" for a in seed_axes]]
        parts.append("")
    for pid in sorted(abstracts):
        text = " ".join(abstracts[pid].split())[:max_chars]
        parts.append(f"[{pid}]\n{text}\n")
    return "\n".join(parts)


def resolve_ids(cited: list[str], paper_ids: set[str]) -> list[str]:
    """Map ids the model wrote to the input's ids: exact match, or the same id with/without the source
    prefix ("2306.14048" -> "arxiv:2306.14048") when exactly one input id matches. Unknown ids are kept as
    they are, so the caller can report them."""
    by_bare: dict[str, list[str]] = {}
    for pid in paper_ids:
        by_bare.setdefault(pid.split(":", 1)[-1].strip().lower(), []).append(pid)
    out = []
    for c in cited:
        c = c.strip().strip("[]")
        matches = [c] if c in paper_ids else by_bare.get(c.split(":", 1)[-1].strip().lower(), [])
        out.append(matches[0] if len(matches) == 1 else c)
    return out


def validate(proposed: list[FacetSpec], paper_ids: set[str]) -> tuple[list[FacetSpec], list[str]]:
    """Keep only facets the input supports. Returns (facets, notes on what was dropped or fixed)."""
    kept, notes, seen = [], [], set()
    proposed = [f.model_copy(update={
        "paper_ids": resolve_ids(f.paper_ids, paper_ids),
        "allowed_values": [v.model_copy(update={"paper_ids": resolve_ids(v.paper_ids, paper_ids)})
                           for v in f.allowed_values]}) for f in proposed]
    for f in proposed:
        name = _snake(f.name)
        if name in RESERVED:
            notes.append(f"dropped '{f.name}': repeats a fixed PaperRecord field")
            continue
        if name in seen:
            notes.append(f"dropped duplicate facet '{f.name}'")
            continue
        cited = set(f.paper_ids) | {p for v in f.allowed_values for p in v.paper_ids}
        unknown = sorted(cited - paper_ids)
        if unknown:
            notes.append(f"'{name}': ignored unknown paper ids {unknown}")
        facet_ids = sorted(set(f.paper_ids) & paper_ids)
        values = []
        for v in f.allowed_values:
            ids = sorted(set(v.paper_ids) & paper_ids)
            if ids:
                values.append(FacetValue(value=v.value.strip(), paper_ids=ids))
            else:
                notes.append(f"'{name}': dropped value '{v.value}' (no supporting paper)")
        facet_ids = sorted(set(facet_ids) | {p for v in values for p in v.paper_ids})
        if f.value_type == "category" and len(values) < 2:
            notes.append(f"dropped '{name}': fewer than 2 supported values")
            continue
        if len(facet_ids) < 2:
            notes.append(f"dropped '{name}': fewer than 2 supporting papers")
            continue
        seen.add(name)
        kept.append(f.model_copy(update={"name": name, "paper_ids": facet_ids, "allowed_values": values}))
    if len(kept) > MAX_FACETS:
        kept.sort(key=lambda f: -len(f.paper_ids))
        notes.append(f"kept the {MAX_FACETS} best-supported of {len(kept)} facets")
        kept = kept[:MAX_FACETS]
    return kept, notes


def _tokens(f: FacetSpec) -> tuple[set[str], set[str]]:
    return set(_snake(f.name).split("_")) - {""}, {_snake(v.value) for v in f.allowed_values}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def same_facet(a: FacetSpec, b: FacetSpec) -> bool:
    """Two samples name the same facet if the names or the value sets mostly overlap."""
    (na, va), (nb, vb) = _tokens(a), _tokens(b)
    return _snake(a.name) == _snake(b.name) or _jaccard(na, nb) >= 0.5 or _jaccard(va, vb) >= 0.5


def consensus(samples: list[list[FacetSpec]], min_votes: Optional[int] = None) -> tuple[list[FacetSpec], list[str]]:
    """Keep facets proposed in at least min_votes samples (default: a majority).
    For each kept facet, the best-supported version wins."""
    if len(samples) <= 1:
        return (samples[0] if samples else []), []
    need = min_votes or len(samples) // 2 + 1
    groups: list[list[FacetSpec]] = []
    for facets in samples:
        for f in facets:
            group = next((g for g in groups if same_facet(g[0], f)), None)
            group.append(f) if group else groups.append([f])
    kept, notes = [], []
    for g in groups:
        if len(g) >= need:
            kept.append(max(g, key=lambda f: (len(f.paper_ids), len(f.allowed_values))))
        else:
            notes.append(f"dropped '{g[0].name}': proposed in {len(g)} of {len(samples)} samples")
    return kept, notes


def propose_schema(topic: str, abstracts: dict[str, str], provider: LLMProvider,
                   samples: int = 1, min_votes: Optional[int] = None,
                   seed_axes: Sequence[str] = ()) -> TopicSchema:
    """Ask the provider `samples` times, validate each answer, keep the consensus.
    seed_axes (e.g. app.topics.Topic.seed_axes) are shown as suggested starting axes; the agent may change
    them, and its facets go through the same checks either way."""
    if not abstracts:
        raise ValueError("no abstracts to build a schema from")
    ids = set(abstracts)
    prompt = build_prompt(topic, abstracts, seed_axes=seed_axes)
    validated, notes = [], []
    for i in range(samples):
        proposed, _usage = provider.extract(SYSTEM, prompt, ProposedSchema)
        facets, n = validate(proposed.facets, ids)
        validated.append(facets)
        notes += [f"sample {i + 1}: {x}" for x in n] if samples > 1 else n
    facets, n = consensus(validated, min_votes)
    return TopicSchema(topic=topic, facets=facets, n_papers=len(ids), samples=samples,
                       validation_notes=notes + n)
