"""Anti-hallucination guard: every evidence quote must appear in the paper text. Owner: Person B."""
import re
from difflib import SequenceMatcher

THRESHOLD = 0.9


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_score(quote: str, source: str) -> float:
    """Best fuzzy match of `quote` against any same-length window of `source` (0..1)."""
    q, s = _norm(quote), _norm(source)
    if not q:
        return 0.0
    if q in s:
        return 1.0
    n, best = len(q), 0.0
    step = max(1, n // 4)
    for i in range(0, max(1, len(s) - n + 1), step):
        best = max(best, SequenceMatcher(None, q, s[i : i + n]).ratio())
    return best


def is_grounded(quote: str, source: str, threshold: float = THRESHOLD) -> bool:
    return quote_score(quote, source) >= threshold
