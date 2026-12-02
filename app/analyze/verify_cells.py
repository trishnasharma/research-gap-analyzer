"""Re-search every empty coverage cell and label it.

Owner: Person A. See docs/WORKFLOW.md.

An empty cell (no paper in our set pairs this method with this dataset) is only a candidate
gap. For each one we search Semantic Scholar and OpenAlex with both entities' aliases and keep
the papers whose title or abstract mentions both:

    retrieval_miss   such a paper exists and is not newer than the seed cutoff: our set missed it
    closed_later     such papers exist, all newer than the cutoff: the gap was real, then closed
    confirmed_empty  no such paper found

The queries and hits are kept as evidence for every label.

    python -m app.analyze.verify_cells --cells data/coverage.json --cutoff 2024-12-18
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Optional

from pydantic import BaseModel

from app.ingest import openalex, semantic_scholar
from app.normalize import synonyms
from app.schemas import CellStatus, CoverageCell

MAX_ALIASES = 2  # per entity, so at most 4 queries per source per cell
HITS_PER_QUERY = 25
OUT_PATH = Path("data/verifications.json")


class Hit(BaseModel):
    source: str  # "semantic_scholar" | "openalex"
    id: str
    title: str
    published: Optional[str] = None  # ISO date, or just a year
    url: Optional[str] = None
    arxiv_id: Optional[str] = None
    after_cutoff: bool = False
    in_corpus: bool = False  # already in our paper set: an extraction miss, not a retrieval miss


class Verification(BaseModel):
    method: str
    dataset: str
    label: CellStatus
    cutoff: Optional[str] = None
    queries: list[str] = []
    hits: list[Hit] = []


# A search function takes a query and returns candidate papers as plain dicts:
# {source, id, title, abstract, published, url, arxiv_id}
SearchFn = Callable[[str], list[dict]]


def s2_search(query: str) -> list[dict]:
    out = []
    for raw in semantic_scholar.search_raw(query, HITS_PER_QUERY):
        arxiv_id = (raw.get("externalIds") or {}).get("ArXiv")
        year = raw.get("year")
        out.append({
            "source": "semantic_scholar",
            "id": raw.get("paperId") or "",
            "title": raw.get("title") or "",
            "abstract": raw.get("abstract") or "",
            "published": raw.get("publicationDate") or (str(year) if year else None),
            "url": f"https://www.semanticscholar.org/paper/{raw.get('paperId')}",
            "arxiv_id": arxiv_id,
        })
    return out


def openalex_search(query: str) -> list[dict]:
    out = []
    for raw in openalex.search_raw(query, HITS_PER_QUERY):
        landing = ((raw.get("primary_location") or {}).get("landing_page_url")) or ""
        match = re.search(r"arxiv\.org/abs/([\w.\-/]+?)(v\d+)?$", landing)
        year = raw.get("publication_year")
        out.append({
            "source": "openalex",
            "id": raw.get("id") or "",
            "title": raw.get("title") or "",
            "abstract": openalex.abstract_text(raw.get("abstract_inverted_index")),
            "published": raw.get("publication_date") or (str(year) if year else None),
            "url": raw.get("id"),
            "arxiv_id": match.group(1) if match else None,
        })
    return out


DEFAULT_SEARCHES: tuple[SearchFn, ...] = (s2_search, openalex_search)


def mentions(text: str, names: Iterable[str]) -> bool:
    """True if any name appears as a whole term; case, spaces and hyphens are flexible.

    "LongBench" does not match inside "LongBench v2": a later version is a different benchmark.
    """
    for name in names:
        tokens = re.findall(r"[A-Za-z0-9∞]+", name)
        if not tokens:
            continue
        pattern = r"(?<![A-Za-z0-9])" + r"[\s\-_/]*".join(map(re.escape, tokens)) + r"(?![A-Za-z0-9])"
        if not re.search(r"v\d+$", name, re.IGNORECASE):
            pattern += r"(?![\s\-_]*v\d)"
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def is_after(published: Optional[str], cutoff: Optional[date]) -> bool:
    """Newer than the cutoff? A bare year only counts as newer when the whole year is."""
    if not published or cutoff is None:
        return False
    if re.fullmatch(r"\d{4}", published):
        return int(published) > cutoff.year
    try:
        return date.fromisoformat(published[:10]) > cutoff
    except ValueError:
        return False


def _dedupe_key(c: dict) -> str:
    return c.get("arxiv_id") or re.sub(r"[^a-z0-9]+", "", (c.get("title") or "").lower())


def verify_with_evidence(
    cell: CoverageCell,
    aliases: Optional[dict[str, list[str]]] = None,
    *,
    cutoff: Optional[date] = None,
    searches: Iterable[SearchFn] = DEFAULT_SEARCHES,
    corpus_ids: Iterable[str] = (),
    context: str = "",
    dataset_type: str = "dataset",
) -> tuple[CoverageCell, Verification]:
    """Label one ``unverified_empty`` cell. Other cells come back unchanged.

    ``aliases`` maps an entity name to its search terms; names it lacks fall back to
    synonyms.yaml. ``context`` (e.g. "KV cache") is appended to every query to keep ambiguous
    names such as "H2O" on topic. ``corpus_ids`` are the paper_ids already in our set.
    """
    if cell.status != CellStatus.unverified_empty:
        return cell, Verification(method=cell.method, dataset=cell.dataset, label=cell.status)
    aliases = aliases or {}
    m_names = aliases.get(cell.method) or synonyms.aliases(cell.method, "method")
    d_names = aliases.get(cell.dataset) or synonyms.aliases(cell.dataset, dataset_type)
    corpus_arxiv = {i.split(":", 1)[1] for i in corpus_ids if i.startswith("arxiv:")}

    queries = [
        " ".join(x for x in (m, d, context) if x)
        for m in m_names[:MAX_ALIASES]
        for d in d_names[:MAX_ALIASES]
    ]
    hits: dict[str, Hit] = {}
    for query in queries:
        for search in searches:
            for cand in search(query):
                text = f"{cand.get('title', '')}. {cand.get('abstract', '')}"
                if not (mentions(text, m_names) and mentions(text, d_names)):
                    continue
                arxiv_id = re.sub(r"v\d+$", "", cand["arxiv_id"]) if cand.get("arxiv_id") else None
                hits.setdefault(_dedupe_key(cand), Hit(
                    source=cand["source"], id=cand["id"], title=cand["title"],
                    published=cand.get("published"), url=cand.get("url"), arxiv_id=arxiv_id,
                    after_cutoff=is_after(cand.get("published"), cutoff),
                    in_corpus=arxiv_id in corpus_arxiv if arxiv_id else False,
                ))

    found = list(hits.values())
    if not found:
        label = CellStatus.confirmed_empty
    elif all(h.after_cutoff for h in found):
        label = CellStatus.closed_later
    else:
        label = CellStatus.retrieval_miss
    evidence = Verification(
        method=cell.method, dataset=cell.dataset, label=label,
        cutoff=cutoff.isoformat() if cutoff else None, queries=queries, hits=found,
    )
    return cell.model_copy(update={"status": label}), evidence


def verify(cell: CoverageCell, aliases: dict[str, list[str]], **kwargs) -> CoverageCell:
    """Targeted Semantic Scholar/OpenAlex query with aliases ->
    confirmed_empty | retrieval_miss | closed_later."""
    return verify_with_evidence(cell, aliases, **kwargs)[0]


def verify_all(
    cells: list[CoverageCell],
    aliases: Optional[dict[str, list[str]]] = None,
    *,
    out_path: Optional[Path] = OUT_PATH,
    **kwargs,
) -> tuple[list[CoverageCell], list[Verification]]:
    """Label every empty cell; write the evidence to ``out_path`` after each cell (resumable)."""
    done: dict[tuple[str, str], Verification] = {}
    if out_path and Path(out_path).exists():
        for raw in json.loads(Path(out_path).read_text(encoding="utf-8")):
            v = Verification(**raw)
            done[(v.method, v.dataset)] = v
    out_cells: list[CoverageCell] = []
    for cell in cells:
        key = (cell.method, cell.dataset)
        if cell.status == CellStatus.unverified_empty and key in done:
            cell = cell.model_copy(update={"status": done[key].label})
        elif cell.status == CellStatus.unverified_empty:
            cell, done[key] = verify_with_evidence(cell, aliases, **kwargs)
            if out_path:
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_text(
                    json.dumps([v.model_dump(mode="json") for v in done.values()], indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        out_cells.append(cell)
    return out_cells, list(done.values())


def write_review_sheet(verifications: list[Verification], path: Path, n: int = 20, seed: int = 0) -> int:
    """CSV of ``n`` labels sampled evenly across the three labels, for the hand check.

    Fill the ``correct`` column with y / n; ``precision_per_label`` reads it back.
    """
    by_label: dict[str, list[Verification]] = {}
    for v in verifications:
        by_label.setdefault(v.label.value, []).append(v)
    rng = random.Random(seed)
    for group in by_label.values():
        rng.shuffle(group)
    picked: list[Verification] = []
    while len(picked) < n and any(by_label.values()):
        for group in by_label.values():
            if group and len(picked) < n:
                picked.append(group.pop())
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "dataset", "label", "top_hit", "hit_published", "hit_url", "correct", "note"])
        for v in picked:
            top = v.hits[0] if v.hits else None
            writer.writerow([
                v.method, v.dataset, v.label.value,
                top.title if top else "", top.published if top else "", top.url if top else "", "", "",
            ])
    return len(picked)


def precision_per_label(path: Path) -> dict[str, dict[str, float]]:
    """{label: {"n": checked, "correct": count, "precision": ratio}} from a filled review sheet."""
    stats: dict[str, dict[str, float]] = {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            answer = row["correct"].strip().lower()
            if answer not in ("y", "n"):
                continue
            s = stats.setdefault(row["label"], {"n": 0, "correct": 0})
            s["n"] += 1
            s["correct"] += answer == "y"
    for s in stats.values():
        s["precision"] = round(s["correct"] / s["n"], 3)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cells", type=Path, required=True, help="JSON list of CoverageCell")
    ap.add_argument("--cutoff", type=date.fromisoformat, required=True, help="seed cutoff, YYYY-MM-DD")
    ap.add_argument("--papers", type=Path, default=Path("data/papers.json"), help="our paper set (PaperMeta list)")
    ap.add_argument("--context", default="KV cache")
    ap.add_argument("--dataset-type", default="dataset", help='alias table for the column entity, e.g. "model"')
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--review-sheet", type=Path, default=None, help="also write a 20-row CSV for the hand check")
    args = ap.parse_args()

    cells = [CoverageCell(**c) for c in json.loads(args.cells.read_text(encoding="utf-8"))]
    corpus = [p["paper_id"] for p in json.loads(args.papers.read_text(encoding="utf-8"))] if args.papers.exists() else []
    labeled, evidence = verify_all(
        cells, out_path=args.out, cutoff=args.cutoff, corpus_ids=corpus,
        context=args.context, dataset_type=args.dataset_type,
    )
    labeled_path = args.cells.with_name(args.cells.stem + "_verified.json")
    labeled_path.write_text(json.dumps([c.model_dump(mode="json") for c in labeled], indent=2), encoding="utf-8")
    counts: dict[str, int] = {}
    for c in labeled:
        counts[c.status.value] = counts.get(c.status.value, 0) + 1
    print(counts, "->", labeled_path, "evidence:", args.out)
    if args.review_sheet:
        print(write_review_sheet(evidence, args.review_sheet), "rows ->", args.review_sheet)


if __name__ == "__main__":
    main()
