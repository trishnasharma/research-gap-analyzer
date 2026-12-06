"""Extraction and architecture metrics (owner: Person C). Pure functions, no network.

- normalize():          canonical form of a value (case, punctuation, spacing, aliases)
- match_values():       one-to-one matching of predicted vs. gold values (exact or fuzzy)
- field_prf():          precision / recall / F1 per field, for one paper
- aggregate():          micro-averaged P/R/F1 per field over many papers
- arch_accuracy():      share of base-model numbers that match the Hugging Face config
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable, Optional

from app.schemas import ArchitectureGraph, Item, PaperRecord
from ui.arch_viz import check_against_config, node_by_type, params

LIST_FIELDS = ["methods", "datasets", "tasks", "metrics", "results", "limitations", "future_work"]
FIELDS = ["research_question"] + LIST_FIELDS
# Free-text fields: exact match is too strict, so they are scored fuzzy unless asked otherwise.
FREE_TEXT_FIELDS = {"research_question", "results", "limitations", "future_work"}
FUZZY_THRESHOLD = 0.8

# Normalized alias -> normalized canonical name. A's synonyms.yaml can replace this later.
ALIASES = {
    "heavy hitter oracle": "h2o",
    "needle in a haystack": "niah",
    "cnn dailymail": "cnn daily mail",
    "cnn dm": "cnn daily mail",
    "full kv cache": "full cache",
    "dense": "full cache",
    "local": "local window",
    "sliding window": "local window",
}


def normalize(value: str, aliases: Optional[dict[str, str]] = None) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces, then map aliases."""
    aliases = ALIASES if aliases is None else aliases
    s = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9.%]+", " ", s)
    s = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", s)   # keep decimal points, drop other dots
    s = re.sub(r"\s+", " ", s).strip()
    return aliases.get(s, s)


def similarity(a: str, b: str) -> float:
    """Fuzzy score in [0, 1]: the best of character ratio and token-set overlap (on normalized text)."""
    if a == b:
        return 1.0
    char = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    tok = len(ta & tb) / len(ta | tb) if ta and tb else 0.0
    return max(char, tok)


def dedup(values: Iterable[str]) -> list[str]:
    """Original values, one per normalized form, in first-seen order. Indices into this list are the
    indices match_values uses (e.g. for `extra` pairs from the semantic matcher)."""
    seen, out = set(), []
    for v in values:
        if v and v.strip() and (k := normalize(v)) not in seen:
            seen.add(k)
            out.append(v)
    return out


def match_values(pred: Iterable[str], gold: Iterable[str], fuzzy: bool = False,
                 threshold: float = FUZZY_THRESHOLD,
                 extra: Optional[list[tuple[int, int]]] = None) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Greedy one-to-one matching on normalized values (best pairs first).

    Returns (matched (pred, gold) pairs, unmatched predictions, unmatched gold values).
    Duplicates after normalization count once. `extra` (pred index, gold index) pairs, indices into
    dedup(pred) / dedup(gold), are added afterwards for items still unmatched (paraphrase matches).
    """
    p = [normalize(v) for v in dedup(pred)]
    g = [normalize(v) for v in dedup(gold)]
    cands = []
    for i, pv in enumerate(p):
        for j, gv in enumerate(g):
            score = 1.0 if pv == gv else (similarity(pv, gv) if fuzzy else 0.0)
            if score >= (threshold if fuzzy else 1.0):
                cands.append((score, i, j))
    cands.sort(key=lambda c: (-c[0], c[1], c[2]))
    used_p, used_g, pairs = set(), set(), []
    for _, i, j in cands:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((p[i], g[j]))
    for i, j in extra or []:
        if 0 <= i < len(p) and 0 <= j < len(g) and i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((p[i], g[j]))
    return pairs, [v for i, v in enumerate(p) if i not in used_p], [v for j, v in enumerate(g) if j not in used_g]


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        # Nothing predicted and nothing to find counts as perfect; nothing predicted otherwise is 0.
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else (1.0 if not self.fn else 0.0)

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else (1.0 if not self.fp else 0.0)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def _values(record: PaperRecord | dict, field: str, skip_needs_review: bool = False) -> list[str]:
    raw = record.get(field) if isinstance(record, dict) else getattr(record, field)
    items = raw if isinstance(raw, list) else ([raw] if raw else [])
    out = []
    for it in items:
        if isinstance(it, Item):
            out.append(it.value)
        elif isinstance(it, dict):
            if skip_needs_review and it.get("needs_review"):
                continue
            out.append(it.get("value", ""))
    return out


def field_prf(pred: PaperRecord | dict, gold: PaperRecord | dict, fuzzy: Optional[bool] = None,
              threshold: float = FUZZY_THRESHOLD, skip_needs_review: bool = False,
              semantic: Optional[dict[str, list[tuple[int, int]]]] = None) -> dict[str, Counts]:
    """TP / FP / FN per field for one paper.

    fuzzy=None (default): exact normalized match for name fields, fuzzy for free-text fields.
    fuzzy=True / False forces one mode for every field.
    semantic: field -> (pred index, gold index) paraphrase pairs from evals.semantic_match, added after
    the exact/fuzzy pass.
    Gold may be the raw JSON dict (so `needs_review` items can be skipped).
    """
    out = {}
    for field in FIELDS:
        use_fuzzy = (field in FREE_TEXT_FIELDS) if fuzzy is None else fuzzy
        pairs, fp, fn = match_values(_values(pred, field), _values(gold, field, skip_needs_review),
                                     use_fuzzy, threshold, (semantic or {}).get(field))
        out[field] = Counts(len(pairs), len(fp), len(fn))
    return out


def aggregate(per_paper: Iterable[dict[str, Counts]]) -> dict[str, Counts]:
    """Micro-average: sum counts per field over papers, plus an "ALL" row over every field."""
    total = {f: Counts() for f in FIELDS}
    for counts in per_paper:
        for f, c in counts.items():
            total[f] = total[f] + c
    total["ALL"] = sum((total[f] for f in FIELDS), Counts())
    return total


def model_name(graph: ArchitectureGraph) -> Optional[str]:
    emb = node_by_type(graph, "embedding")
    return params(emb).get("model") if emb else None


def arch_accuracy(graph: ArchitectureGraph, config: dict) -> tuple[float, list[dict]]:
    """Share of checked base-model numbers that match the HF config (reuses check_against_config)."""
    rows = check_against_config(graph, config)
    return (sum(r["match"] for r in rows) / len(rows) if rows else 0.0), rows


def arch_accuracy_all(graphs: Iterable[ArchitectureGraph], configs: dict) -> dict:
    """Accuracy over all graphs whose base model has a reference config.

    Returns {"accuracy": share of all checked numbers that match, "per_paper": [...], "no_config": [...]}.
    """
    per_paper, no_config, hits, total = [], [], 0, 0
    for g in graphs:
        cfg = configs.get(model_name(g) or "")
        if not isinstance(cfg, dict):
            no_config.append(g.paper_id)
            continue
        acc, rows = arch_accuracy(g, cfg)
        hits += sum(r["match"] for r in rows)
        total += len(rows)
        per_paper.append({"paper_id": g.paper_id, "model": model_name(g), "accuracy": acc,
                          "mismatches": [r["setting"] for r in rows if not r["match"]]})
    return {"accuracy": hits / total if total else None, "per_paper": per_paper, "no_config": no_config}
