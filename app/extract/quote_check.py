"""Anti-hallucination guard: every evidence quote must appear in the paper text. Owner: Person B."""
import re
import unicodedata
from difflib import SequenceMatcher

from app.schemas import Item, KVMethodProfile, PaperExtraction

THRESHOLD = 0.9
MAX_FUZZY_QUOTE_CHARS = 600  # fuzzy windows are O(len(source)); long "quotes" are almost surely not verbatim


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("­", "").replace("-\n", "")
    s = re.sub(r"[‘’“”]", "'", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_score(quote: str, source: str, stop_at: float = 1.01) -> float:
    """Best fuzzy match of `quote` against any same-length window of `source` (0..1).
    Stops early once a window scores >= stop_at."""
    q, s = _norm(quote), _norm(source)
    if not q:
        return 0.0
    if q in s:
        return 1.0
    if len(q) > MAX_FUZZY_QUOTE_CHARS:
        return 0.0
    n, best = len(q), 0.0
    step = max(1, n // 4)
    for i in range(0, max(1, len(s) - n + 1), step):
        best = max(best, SequenceMatcher(None, q, s[i : i + n]).ratio())
        if best >= stop_at:
            break
    return best


def is_grounded(quote: str, source: str, threshold: float = THRESHOLD) -> bool:
    """True if the quote appears in `source` (fuzzy). A quote with '...' must have every segment present."""
    parts = [p for p in re.split(r"\.\.\.|…", quote) if p.strip()]
    if len(parts) > 1:
        parts = [p for p in parts if len(_norm(p)) >= 8] or []
        return bool(parts) and all(quote_score(p, source, threshold) >= threshold for p in parts)
    return quote_score(quote, source, threshold) >= threshold


_ITEM_FIELDS = ["methods", "datasets", "tasks", "metrics", "results", "limitations", "future_work"]


def check_record(rec: PaperExtraction, source: str, threshold: float = THRESHOLD) -> tuple[PaperExtraction, dict]:
    """Drop every item whose quote is not in `source`. Returns (cleaned copy, stats)."""
    out = rec.model_copy(deep=True)
    total = kept = 0

    def keep(item: Item) -> bool:
        nonlocal total, kept
        total += 1
        ok = is_grounded(item.evidence.quote, source, threshold)
        kept += ok
        return ok

    for f in _ITEM_FIELDS:
        setattr(out, f, [i for i in getattr(rec, f) if keep(i)])
    if rec.research_question is not None and not keep(rec.research_question):
        out.research_question = None
    if rec.kv is not None:
        out.kv = rec.kv.model_copy(update={"base_models": [i for i in rec.kv.base_models if keep(i)]})
    stats = {"total": total, "kept": kept, "dropped": total - kept,
             "grounded_pct": round(100.0 * kept / total, 1) if total else None}
    return out, stats
