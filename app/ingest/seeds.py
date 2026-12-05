"""Build a seed list for a new topic from search (owner: Person C; uses Person A's search clients).

The KV-cache seed list (data/seed_ids.txt) was read off a survey's reference list by hand. For a new
topic this collects candidates from Semantic Scholar relevance search (OpenAlex if S2 refuses),
keeps arXiv papers whose title or abstract matches the topic, ranks them by citations and writes
the top N in the same format as data/seed_ids.txt, for a person to review before ingest:

    python -m app.ingest.seeds --topic spec-decoding --out data/seed_ids_spec.txt
    python -m app.ingest.run --seeds data/seed_ids_spec.txt --data-dir data/topics/spec-decoding

Only metadata is fetched here (no PDFs). Responses are cached under data/raw/ by A's clients.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from app.ingest import arxiv, openalex, semantic_scholar

SURVEY = re.compile(r"\b(survey|review|tutorial|overview|position paper)\b", re.I)


@dataclass
class TopicSearch:
    name: str
    queries: list[str]
    must_match: str                                   # regex on title + abstract
    families: list[tuple[str, str]] = field(default_factory=list)   # (label, regex), title first, then abstract
    default_family: str = "other"
    years: tuple[int, int] = (2018, 2026)
    drop: dict[str, str] = field(default_factory=dict)      # arXiv id -> why it is off-topic (from review)
    include: dict[str, str] = field(default_factory=dict)   # arXiv id -> why it is added by hand (search missed it)


TOPICS = {
    "spec-decoding": TopicSearch(
        name="Speculative decoding for LLM inference",
        queries=["speculative decoding large language models", "speculative sampling language model inference",
                 "draft model verification LLM decoding", "self-speculative decoding",
                 "multiple decoding heads draft tokens", "tree-based speculative inference",
                 "lookahead decoding parallel", "retrieval-based speculative decoding"],
        must_match=r"speculat|draft(ing)? (model|token)|draft-then-verify|lookahead decoding|blockwise parallel decoding",
        families=[("benchmark", r"\bbenchmark\b|\bevaluat\w+ of speculative"),
                  ("retrieval / n-gram", r"retriev|n-gram|lookup|lookahead|\bREST\b|prompt lookup"),
                  ("draft heads", r"\bheads?\b|medusa|hydra|eagle|feature-level"),
                  ("self-draft", r"self-speculat|layer[- ]skip|early[- ]exit|skip(ping)? layers"),
                  ("tree verification", r"\btree\b")],
        default_family="draft model",
        drop={"2311.14479": "controlled text generation; speculative sampling only as a side note",
              "2501.05370": "image diffusion models, not language-model decoding",
              "2410.16033": "inference-time alignment (best-of-N), not decoding speed",
              "2504.12329": "small-model reasoning guidance, not speculative decoding",
              "2504.07891": "speculative reasoning steps, not token-level speculative decoding",
              "2410.05165": "recommendation systems application",
              "2507.22424": "robotics vision-language-action models",
              "2502.15470": "processing-in-memory hardware design"},
        include={"1811.03115": "blockwise parallel decoding, the precursor of speculative decoding",
                 "2302.07863": "Big Little Decoder, early draft/verify method",
                 "2309.08168": "Draft & Verify, self-speculative decoding",
                 "2310.07177": "online speculative decoding (drafter adapts to traffic)",
                 "2310.15141": "SpecTr, multiple drafts via optimal transport",
                 "2311.08252": "REST, retrieval-based drafting",
                 "2312.11462": "cascade speculative drafting",
                 "2402.02057": "Lookahead decoding, n-gram drafting without a draft model",
                 "2402.05109": "Hydra, sequential draft heads",
                 "2402.12374": "Sequoia, hardware-aware draft trees",
                 "2404.16710": "LayerSkip, early-exit self-speculative decoding"},
    ),
}


@dataclass
class Candidate:
    arxiv_id: str
    title: str
    abstract: str
    date: str          # YYYY-MM-DD or YYYY
    citations: int
    source: str


def from_s2(raw: dict[str, Any]) -> Optional[Candidate]:
    aid = (raw.get("externalIds") or {}).get("ArXiv")
    if not aid:
        return None
    return Candidate(aid, raw.get("title") or "", raw.get("abstract") or "",
                     raw.get("publicationDate") or str(raw.get("year") or ""), raw.get("citationCount") or 0, "s2")


def from_openalex(work: dict[str, Any]) -> Optional[Candidate]:
    aid = openalex.arxiv_id(work)
    if not aid:
        return None
    return Candidate(aid, work.get("title") or work.get("display_name") or "",
                     openalex.abstract_text(work.get("abstract_inverted_index")),
                     work.get("publication_date") or str(work.get("publication_year") or ""),
                     work.get("cited_by_count") or 0, "openalex")


def family(c: Candidate, spec: TopicSearch) -> str:
    for text in (c.title, c.abstract):
        label = next((label for label, rx in spec.families if re.search(rx, text, re.I)), None)
        if label:
            return label
    return spec.default_family


def select(cands: list[Candidate], spec: TopicSearch, n: int = 50,
           added: Optional[list[Candidate]] = None) -> tuple[list[Candidate], list[Candidate]]:
    """(n seeds: top method papers by citations, then the hand-added ones; surveys found).
    Dedupes by arXiv id, keeping the higher count; ids in spec.drop never appear."""
    added = added or []
    best: dict[str, Candidate] = {}
    for c in cands:
        if re.sub(r"v\d+$", "", c.arxiv_id) in spec.drop:
            continue
        if not c.title or not re.search(spec.must_match, f"{c.title} {c.abstract}", re.I):
            continue
        year = int(c.date[:4]) if c.date[:4].isdigit() else 0
        if not spec.years[0] <= year <= spec.years[1]:
            continue
        key = re.sub(r"v\d+$", "", c.arxiv_id)
        if key not in best or c.citations > best[key].citations:
            best[key] = Candidate(key, c.title, c.abstract, c.date, c.citations, c.source)
    ranked = sorted(best.values(), key=lambda c: (-c.citations, c.date))
    surveys = [c for c in ranked if SURVEY.search(c.title)]
    methods = [c for c in ranked if not SURVEY.search(c.title)]
    keep = {c.arxiv_id for c in added}
    methods = [c for c in methods if c.arxiv_id not in keep]
    return methods[:max(n - len(added), 0)] + added, surveys


def hand_added(spec: TopicSearch, raw_dir: Path = Path("data/raw"), fetch: Callable = arxiv.fetch_meta) -> list[Candidate]:
    """spec.include, with titles read from the arXiv API (so a mistyped id is caught, not written)."""
    if not spec.include:
        return []
    return [Candidate(m.arxiv_id, m.title, m.abstract or "", str(m.year or ""), -1, "hand")
            for m in fetch(list(spec.include), raw_dir=raw_dir)]


def collect(spec: TopicSearch, per_query: int = 100, raw_dir: Path = Path("data/raw"),
            s2: Callable = semantic_scholar.search_raw, oa: Callable = openalex.search_raw) -> tuple[list[Candidate], list[str]]:
    """Candidates from every query, and notes on any source that failed."""
    out, notes = [], []
    for q in spec.queries:
        try:
            out += [c for c in map(from_s2, s2(q, per_query, raw_dir=raw_dir)) if c]
            continue
        except (semantic_scholar.SemanticScholarError, httpx.HTTPError) as exc:
            notes.append(f"S2 failed for {q!r} ({str(exc)[:80]}); used OpenAlex")
        try:
            out += [c for c in map(from_openalex, oa(q, per_query, raw_dir=raw_dir)) if c]
        except httpx.HTTPError as exc:
            notes.append(f"OpenAlex failed for {q!r} ({str(exc)[:80]})")
    return out, notes


def render(spec: TopicSearch, chosen: list[Candidate], surveys: list[Candidate], notes: list[str],
           today: Optional[str] = None) -> str:
    today = today or dt.date.today().isoformat()
    clean = lambda s: re.sub(r"\s+", " ", s).strip()
    lines = [f"# Seed set for the Research Gap Analyzer: {spec.name}",
             f"# Built by app/ingest/seeds.py on {today} from search (Semantic Scholar, OpenAlex fallback):",
             *[f"#   query: {q}" for q in spec.queries],
             f"# Kept: arXiv papers matching /{spec.must_match}/, {spec.years[0]}-{spec.years[1]}, surveys left out,",
             "# ranked by citation count. Family labels are ours, from keyword rules on titles and abstracts.",
             "# Reviewed: off-topic hits dropped and missed papers added by hand (lists in app/ingest/seeds.py).",
             *[f"# note: {x}" for x in notes], "#",
             "# --- seed: top papers by citations ---"]
    for c in chosen:
        cites = "added by hand" if c.source == "hand" else f"{c.citations} cites"
        lines.append(f"arxiv:{c.arxiv_id}  # {c.date} | {family(c, spec)} | {cites} | {clean(c.title)}")
    if spec.drop:
        lines += ["#", "# --- dropped in review (off-topic) ---"]
        lines += [f"# arxiv:{i}  # {why}" for i, why in spec.drop.items()]
    if surveys:
        lines += ["#", "# --- surveys found (not in the seed; useful to cross-check coverage) ---"]
        lines += [f"# arxiv:{c.arxiv_id}  # {c.date} | {c.citations} cites | {clean(c.title)}" for c in surveys[:10]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--topic", choices=sorted(TOPICS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--per-query", type=int, default=100)
    args = ap.parse_args()
    spec = TOPICS[args.topic]
    cands, notes = collect(spec, args.per_query)
    chosen, surveys = select(cands, spec, args.n, added=hand_added(spec))
    args.out.write_text(render(spec, chosen, surveys, notes), encoding="utf-8", newline="\n")
    print(f"{len(cands)} hits -> {len(chosen)} seeds, {len(surveys)} surveys -> {args.out}")
    for n in notes:
        print("note:", n)


if __name__ == "__main__":
    main()
