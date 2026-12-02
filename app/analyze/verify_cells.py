"""Re-search every empty coverage cell and label it.

Owner: Person A. See docs/WORKFLOW.md.

An empty cell (no paper in our set pairs this method with this dataset) is only a candidate
gap. For each one we search Semantic Scholar and OpenAlex with both entities' aliases and keep
the papers whose title or abstract mentions both:

    retrieval_miss   such a paper exists and is not newer than the seed cutoff: our set missed it
    closed_later     such papers exist, all newer than the cutoff: the gap was real, then closed
    confirmed_empty  no such paper found

The queries and hits are kept as evidence for every label. A cell is only labeled when at
least one source answered: if every search failed (rate limit, no network) it stays
``unverified_empty`` with the errors recorded, because "we could not search" must never be
reported as "nothing exists".

    python -m app.analyze.verify_cells --records data/extractions/records.json --cutoff 2024-12-18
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
    sources_ok: list[str] = []  # sources that answered at least one query
    errors: list[str] = []  # "source: reason" for searches that failed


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
        year = raw.get("publication_year")
        out.append({
            "source": "openalex",
            "id": raw.get("id") or "",
            "title": raw.get("title") or "",
            "abstract": openalex.abstract_text(raw.get("abstract_inverted_index")),
            "published": raw.get("publication_date") or (str(year) if year else None),
            "url": raw.get("id"),
            "arxiv_id": openalex.arxiv_id(raw),
        })
    return out


SEARCHES: dict[str, SearchFn] = {"semantic_scholar": s2_search, "openalex": openalex_search}
DEFAULT_SEARCHES: tuple[SearchFn, ...] = (s2_search, openalex_search)
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")


def plain(text: str) -> str:
    """Strip the LaTeX and Unicode markup that titles and abstracts carry.

    arXiv writes H2O as "H$_2$O" and OpenAlex sometimes as "H₂O"; both become "H2O".
    """
    text = text.translate(_SUBSCRIPTS)
    text = re.sub(r"\\[a-zA-Z]+\s*", "", text)  # \mathrm, \text, ...
    return re.sub(r"[${}^_\\]", "", text)


def mentions(text: str, names: Iterable[str]) -> bool:
    """True if any name appears as a whole term; spaces and hyphens are flexible.

    Case is ignored for long names, but a short single-word name (five letters or fewer: CaM,
    GEAR, RULER, H2O) must match exactly, or "gear" and "ruler" in ordinary prose would count.
    "LongBench" does not match inside "LongBench v2": a later version is a different benchmark.
    """
    text = plain(text)
    for name in names:
        tokens = re.findall(r"[A-Za-z0-9∞]+", plain(name))
        if not tokens:
            continue
        pattern = r"(?<![A-Za-z0-9])" + r"[\s\-_/]*".join(map(re.escape, tokens)) + r"(?![A-Za-z0-9])"
        if not re.search(r"v\d+$", name, re.IGNORECASE):
            pattern += r"(?![\s\-_]*v\d)"
        exact = len(tokens) == 1 and len(tokens[0]) <= 5
        if re.search(pattern, text, 0 if exact else re.IGNORECASE):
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


def _title_key(title: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def _source_name(search: SearchFn) -> str:
    for name, fn in SEARCHES.items():
        if fn is search:
            return name
    return getattr(search, "__name__", "search")


def verify_with_evidence(
    cell: CoverageCell,
    aliases: Optional[dict[str, list[str]]] = None,
    *,
    cutoff: Optional[date] = None,
    searches: Iterable[SearchFn] = DEFAULT_SEARCHES,
    corpus_ids: Iterable[str] = (),
    corpus_titles: Iterable[str] = (),
    context: str = "",
    dataset_type: str = "dataset",
    max_aliases: int = MAX_ALIASES,
) -> tuple[CoverageCell, Verification]:
    """Label one ``unverified_empty`` cell. Other cells come back unchanged.

    ``aliases`` maps an entity name to its search terms; names it lacks fall back to
    synonyms.yaml. ``context`` (e.g. "KV cache") is appended to every query to keep ambiguous
    names such as "H2O" on topic. ``corpus_ids`` / ``corpus_titles`` describe the papers already
    in our set, so a hit among them is flagged ``in_corpus`` (an extraction miss).
    """
    if cell.status != CellStatus.unverified_empty:
        return cell, Verification(method=cell.method, dataset=cell.dataset, label=cell.status)
    aliases = aliases or {}
    m_names = aliases.get(cell.method) or synonyms.aliases(cell.method, "method")
    d_names = aliases.get(cell.dataset) or synonyms.aliases(cell.dataset, dataset_type)
    corpus_arxiv = {re.sub(r"v\d+$", "", i.split(":", 1)[1]) for i in corpus_ids if i.startswith("arxiv:")}
    corpus_title_keys = {_title_key(t) for t in corpus_titles if t}

    queries = [
        " ".join(x for x in (m, d, context) if x)
        for m in m_names[:max_aliases]
        for d in d_names[:max_aliases]
    ]
    hits: list[Hit] = []
    seen_arxiv: set[str] = set()
    seen_titles: set[str] = set()
    sources_ok: list[str] = []
    errors: list[str] = []
    for search in searches:
        source = _source_name(search)
        for query in queries:
            try:
                candidates = search(query)
            except Exception as exc:  # one source being down must not sink the others
                errors.append(f"{source}: {type(exc).__name__}: {exc}"[:200])
                break  # this source is failing; do not hammer it with the remaining queries
            if source not in sources_ok:
                sources_ok.append(source)
            for cand in candidates:
                text = f"{cand.get('title', '')}. {cand.get('abstract', '')}"
                if not (mentions(text, m_names) and mentions(text, d_names)):
                    continue
                arxiv_id = re.sub(r"v\d+$", "", cand["arxiv_id"]) if cand.get("arxiv_id") else None
                title_key = _title_key(cand.get("title"))
                if (arxiv_id and arxiv_id in seen_arxiv) or (title_key and title_key in seen_titles):
                    continue  # the same paper, already found by another query or source
                seen_arxiv.update([arxiv_id] if arxiv_id else [])
                seen_titles.update([title_key] if title_key else [])
                hits.append(Hit(
                    source=cand["source"], id=cand["id"], title=cand["title"],
                    published=cand.get("published"), url=cand.get("url"), arxiv_id=arxiv_id,
                    after_cutoff=is_after(cand.get("published"), cutoff),
                    in_corpus=bool((arxiv_id and arxiv_id in corpus_arxiv) or title_key in corpus_title_keys),
                ))

    if hits and not all(h.after_cutoff for h in hits):
        label = CellStatus.retrieval_miss
    elif hits:
        label = CellStatus.closed_later
    elif sources_ok:
        label = CellStatus.confirmed_empty
    else:
        label = CellStatus.unverified_empty  # nothing answered: we know nothing about this cell
    evidence = Verification(
        method=cell.method, dataset=cell.dataset, label=label,
        cutoff=cutoff.isoformat() if cutoff else None, queries=queries, hits=hits,
        sources_ok=sources_ok, errors=errors,
    )
    return cell.model_copy(update={"status": label}), evidence


def verify(cell: CoverageCell, aliases: dict[str, list[str]], **kwargs) -> CoverageCell:
    """Targeted Semantic Scholar/OpenAlex query with aliases ->
    confirmed_empty | retrieval_miss | closed_later."""
    return verify_with_evidence(cell, aliases, **kwargs)[0]


GIVE_UP_AFTER = 2  # cells in a row on which a source failed before it is dropped for the run


def verify_all(
    cells: list[CoverageCell],
    aliases: Optional[dict[str, list[str]]] = None,
    *,
    out_path: Optional[Path] = OUT_PATH,
    searches: Iterable[SearchFn] = DEFAULT_SEARCHES,
    **kwargs,
) -> tuple[list[CoverageCell], list[Verification]]:
    """Label every empty cell; write the evidence to ``out_path`` after each cell (resumable).

    A re-run skips cells that already have a label in ``out_path`` and retries those that are
    still ``unverified_empty``. Delete the file to start over (e.g. after changing the cutoff).
    A source that fails on two cells in a row (rate limit, budget used up) is dropped for the
    rest of the run, so the run does not spend its time waiting on it.
    """
    done: dict[tuple[str, str], Verification] = {}
    if out_path and Path(out_path).exists():
        for raw in json.loads(Path(out_path).read_text(encoding="utf-8")):
            v = Verification(**raw)
            done[(v.method, v.dataset)] = v
    active = list(searches)
    failing: dict[str, int] = {}
    out_cells: list[CoverageCell] = []
    for cell in cells:
        key = (cell.method, cell.dataset)
        finished = key in done and done[key].label != CellStatus.unverified_empty
        if cell.status == CellStatus.unverified_empty and finished:
            cell = cell.model_copy(update={"status": done[key].label})
        elif cell.status == CellStatus.unverified_empty:
            cell, evidence = verify_with_evidence(cell, aliases, searches=active, **kwargs)
            done[key] = evidence
            failed = {e.split(":", 1)[0] for e in evidence.errors}
            for search in list(active):
                name = _source_name(search)
                failing[name] = failing.get(name, 0) + 1 if name in failed else 0
                if failing[name] >= GIVE_UP_AFTER:
                    active.remove(search)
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


def cells_from_records(path: Path) -> list[CoverageCell]:
    """Build the method x dataset matrix from a JSON list of PaperRecord, names normalized first."""
    from app.analyze import coverage
    from app.schemas import PaperRecord

    records = [PaperRecord(**r) for r in json.loads(Path(path).read_text(encoding="utf-8"))]
    return coverage.build([synonyms.normalize_record(r) for r in records])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cells", type=Path, help="JSON list of CoverageCell")
    src.add_argument("--records", type=Path, help="JSON list of PaperRecord; the matrix is built from it")
    ap.add_argument("--cutoff", type=date.fromisoformat, required=True, help="seed cutoff, YYYY-MM-DD")
    ap.add_argument("--papers", type=Path, default=Path("data/papers.json"), help="our paper set (PaperMeta list)")
    ap.add_argument("--context", default="KV cache")
    ap.add_argument("--dataset-type", default="dataset", help='alias table for the column entity, e.g. "model"')
    ap.add_argument("--sources", default="semantic_scholar,openalex", help="comma-separated, in order")
    ap.add_argument("--max-aliases", type=int, default=MAX_ALIASES,
                    help="names tried per entity; queries per cell and source = this squared")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--review-sheet", type=Path, default=None, help="also write a 20-row CSV for the hand check")
    args = ap.parse_args()

    if args.cells:
        cells = [CoverageCell(**c) for c in json.loads(args.cells.read_text(encoding="utf-8"))]
        labeled_path = args.cells.with_name(args.cells.stem + "_verified.json")
    else:
        cells = cells_from_records(args.records)
        labeled_path = args.out.with_name("coverage_verified.json")
    papers = json.loads(args.papers.read_text(encoding="utf-8")) if args.papers.exists() else []
    labeled, evidence = verify_all(
        cells, out_path=args.out, cutoff=args.cutoff,
        searches=[SEARCHES[name.strip()] for name in args.sources.split(",") if name.strip()],
        corpus_ids=[p["paper_id"] for p in papers], corpus_titles=[p.get("title", "") for p in papers],
        context=args.context, dataset_type=args.dataset_type, max_aliases=max(1, args.max_aliases),
    )
    labeled_path.parent.mkdir(parents=True, exist_ok=True)
    labeled_path.write_text(json.dumps([c.model_dump(mode="json") for c in labeled], indent=2), encoding="utf-8")
    counts: dict[str, int] = {}
    for c in labeled:
        counts[c.status.value] = counts.get(c.status.value, 0) + 1
    print(counts, "->", labeled_path, "evidence:", args.out)
    failed = sorted({e.split(":", 1)[0] for v in evidence for e in v.errors})
    if failed:
        print("searches failed on:", ", ".join(failed), "- see 'errors' in", args.out)
    if counts.get("unverified_empty"):
        print(counts["unverified_empty"], "cells could not be checked at all; re-run to retry them.")
    if args.review_sheet:
        done = [v for v in evidence if v.label != CellStatus.unverified_empty]
        print(write_review_sheet(done, args.review_sheet), "rows ->", args.review_sheet)


if __name__ == "__main__":
    main()
