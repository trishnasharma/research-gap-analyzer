"""Coverage matrices from paper records. Owner: Person B.

`build(records)` is the technique x dataset matrix the dashboard uses. Pass `canon` (a callable name -> canonical name,
e.g. A's app.normalize.synonyms.canonicalize) so synonyms collapse; without it an alias splits one method into
several rows and invents fake gaps.
"""
import re
from collections import defaultdict
from typing import Callable, Optional

from app.schemas import CellStatus, CoverageCell, Item, PaperRecord

Canon = Callable[[str], str]


def _identity(name: str) -> str:
    return name.strip()


def bucket_context(tokens: Optional[int]) -> Optional[str]:
    if not tokens:
        return None
    for hi, label in [(4096, "<=4k"), (16384, "4k-16k"), (65536, "16k-64k"), (262144, "64k-256k")]:
        if tokens <= hi:
            return label
    return ">256k"


def _values(items: list[Item], canon: Canon) -> set[str]:
    return {canon(i.value) for i in items if i.value.strip()}


def _datasets(r: PaperRecord, canon: Canon) -> set[str]:
    return _values(r.datasets, canon)


def _context(r: PaperRecord, canon: Canon) -> set[str]:
    b = bucket_context(r.kv.max_context_tested) if r.kv else None
    return {b} if b else set()


def _base_models(r: PaperRecord, canon: Canon) -> set[str]:
    return _values(r.kv.base_models, canon) if r.kv else set()


COLUMNS: dict[str, Callable[[PaperRecord, Canon], set[str]]] = {
    "technique_x_dataset": _datasets,
    "technique_x_context": _context,
    "technique_x_base_model": _base_models,
}


def build_matrix(records: list[PaperRecord], columns: Callable[[PaperRecord, Canon], set[str]],
                 canon: Optional[Canon] = None) -> list[CoverageCell]:
    """Rows = methods; cells = papers reporting BOTH the method and that column value."""
    canon = canon or _identity
    papers: dict[tuple[str, str], set[str]] = defaultdict(set)
    rows: set[str] = set()
    cols: set[str] = set()
    for r in records:
        ms, cs = _values(r.methods, canon), columns(r, canon)
        rows |= ms
        cols |= cs
        for m in ms:
            for c in cs:
                papers[(m, c)].add(r.paper_id)
    out = []
    for m in sorted(rows):
        for c in sorted(cols):
            ids = sorted(papers.get((m, c), ()))
            out.append(CoverageCell(method=m, dataset=c, paper_ids=ids,
                                    status=CellStatus.covered if ids else CellStatus.unverified_empty))
    return out


def build(records: list[PaperRecord], canon: Optional[Canon] = None) -> list[CoverageCell]:
    """technique x dataset (the dashboard's heatmap)."""
    return build_matrix(records, _datasets, canon)


KV_COLUMNS = {"technique_x_context", "technique_x_base_model"}   # read paper.kv (KV-cache topic only)


def build_all(records: list[PaperRecord], canon: Optional[Canon] = None) -> dict[str, list[CoverageCell]]:
    """Every matrix in COLUMNS. The ones built from paper.kv are left out when no record has a kv profile
    (topics other than KV cache), instead of being returned as empty matrices."""
    has_kv = any(r.kv for r in records)
    return {name: build_matrix(records, fn, canon) for name, fn in COLUMNS.items()
            if has_kv or name not in KV_COLUMNS}


def meaningful_empty_cells(cells: list[CoverageCell], min_row_papers: int = 2, min_col_papers: int = 2
                           ) -> list[CoverageCell]:
    """Empty cells whose method AND column each appear in >= N papers elsewhere. A method seen in one paper has
    'gaps' against everything, which says nothing."""
    row_p: dict[str, set[str]] = defaultdict(set)
    col_p: dict[str, set[str]] = defaultdict(set)
    for c in cells:
        row_p[c.method].update(c.paper_ids)
        col_p[c.dataset].update(c.paper_ids)
    # confirmed_empty = the gap check verified it (the strongest gaps); retrieval_miss / closed_later are not gaps
    return [c for c in cells if not c.paper_ids
            and c.status in (CellStatus.unverified_empty, CellStatus.confirmed_empty)
            and len(row_p[c.method]) >= min_row_papers and len(col_p[c.dataset]) >= min_col_papers]
