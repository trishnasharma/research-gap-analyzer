"""Merge different names for the same entity (MQA == multi-query attention).

Owner: Person A. See docs/WORKFLOW.md.

Known names come from ``synonyms.yaml``. Unknown names are never merged automatically:
``suggest_merges`` prints candidate pairs and a human adds the approved ones to the table.

    python -m app.normalize.synonyms data/extractions/records.json
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional, Sequence

import yaml

from app.schemas import Item, PaperRecord

TABLE_PATH = Path(__file__).with_name("synonyms.yaml")
SUGGEST_THRESHOLD = 0.9
# PaperRecord field -> entity type in synonyms.yaml
FIELD_TYPES = {"methods": "method", "datasets": "dataset", "tasks": "task", "metrics": "metric"}

Embed = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def key(name: str) -> str:
    """Comparison key: lower case, letters and digits only ("Llama 2-7B" -> "llama27b")."""
    return re.sub(r"[^a-z0-9∞]+", "", name.lower())


@lru_cache(maxsize=None)
def load_table(path: Path = TABLE_PATH) -> dict[str, dict[str, list[str]]]:
    """{entity type: {canonical: [aliases]}}"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {t: {c: list(a or []) for c, a in (names or {}).items()} for t, names in raw.items()}


@lru_cache(maxsize=None)
def _lookup(entity_type: str, path: Path = TABLE_PATH) -> dict[str, str]:
    out: dict[str, str] = {}
    for canonical, aliases in load_table(path).get(entity_type, {}).items():
        for name in (canonical, *aliases):
            other = out.setdefault(key(name), canonical)
            if other != canonical:
                raise ValueError(f"{name!r} is listed under both {other!r} and {canonical!r} ({entity_type})")
    return out


def canonicalize(name: str, entity_type: str) -> str:
    """Synonym table first, then embedding similarity for unknown names.

    The embedding step is ``suggest_merges``: it proposes, a human approves, and the approved
    pair goes into the table. A name the table does not know comes back with tidy whitespace.
    """
    clean = re.sub(r"\s+", " ", name).strip()
    table = _lookup(entity_type)
    # "H2O (Heavy-Hitter Oracle)" and "Heavy-Hitter Oracle (H2O)": try the whole name, then the
    # name without its bracket, then what is inside the bracket.
    outside = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", "", clean).strip()
    inside = re.findall(r"[\(\[]([^\)\]]+)[\)\]]", clean)
    for candidate in (clean, outside, *inside):
        if candidate and key(candidate) in table:
            return table[key(candidate)]
    return clean


def aliases(name: str, entity_type: str) -> list[str]:
    """Canonical name followed by its aliases (the search terms for cell verification)."""
    canonical = canonicalize(name, entity_type)
    return [canonical, *load_table().get(entity_type, {}).get(canonical, [])]


def normalize_record(record: PaperRecord) -> PaperRecord:
    """Copy of the record with canonical method / dataset / task / metric names, duplicates merged."""
    update = {}
    for field, entity_type in FIELD_TYPES.items():
        seen: dict[str, Item] = {}
        for item in getattr(record, field):
            canonical = canonicalize(item.value, entity_type)
            seen.setdefault(canonical, item.model_copy(update={"value": canonical}))
        update[field] = list(seen.values())
    return record.model_copy(update=update)


def _numbers(name: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\d+", name))


def _trigrams(name: str) -> Counter:
    k = f"  {key(name)} "
    return Counter(k[i : i + 3] for i in range(len(k) - 2))


def _cosine(a, b) -> float:
    if isinstance(a, Counter):
        dot = sum(v * b[t] for t, v in a.items())
        na, nb = (math.sqrt(sum(v * v for v in x.values())) for x in (a, b))
    else:
        dot = sum(x * y for x, y in zip(a, b))
        na, nb = (math.sqrt(sum(x * x for x in v)) for v in (a, b))
    return dot / (na * nb) if na and nb else 0.0


def suggest_merges(
    names: Sequence[str],
    entity_type: str,
    *,
    embed: Optional[Embed] = None,
    threshold: float = SUGGEST_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """Pairs of distinct canonical names that look like the same entity: (a, b, similarity).

    ``embed`` maps names to vectors (e.g. a sentence-transformers model's ``encode``); without
    it, character-trigram similarity is used, which needs no model or network. Names whose
    numbers differ are never suggested: LongBench / LongBench v2 and Llama-2-7B / Llama-2-13B
    are different things however close the strings are.
    """
    canon = sorted({canonicalize(n, entity_type) for n in names if n and n.strip()})
    vectors = list(embed(canon)) if embed else [_trigrams(n) for n in canon]
    pairs = []
    for i, a in enumerate(canon):
        for j in range(i + 1, len(canon)):
            b = canon[j]
            if _numbers(a) != _numbers(b):
                continue
            score = _cosine(vectors[i], vectors[j])
            if score >= threshold:
                pairs.append((a, b, round(score, 3)))
    return sorted(pairs, key=lambda p: -p[2])


def collect_names(records: Sequence[PaperRecord]) -> dict[str, list[str]]:
    """Every distinct raw name per entity type across the records."""
    out: dict[str, set[str]] = {t: set() for t in FIELD_TYPES.values()}
    for record in records:
        for field, entity_type in FIELD_TYPES.items():
            out[entity_type].update(item.value for item in getattr(record, field))
    return {t: sorted(v) for t, v in out.items()}


def main(argv: Optional[list[str]] = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit("usage: python -m app.normalize.synonyms <records.json>")
    records = [PaperRecord(**r) for r in json.loads(Path(args[0]).read_text(encoding="utf-8"))]
    for entity_type, names in collect_names(records).items():
        known = _lookup(entity_type)
        unknown = [n for n in names if key(n) not in known]
        print(f"\n[{entity_type}] {len(names)} names, {len(unknown)} not in synonyms.yaml")
        for a, b, score in suggest_merges(names, entity_type, threshold=0.75):
            print(f"  merge?  {a!r}  ~  {b!r}  ({score})")


if __name__ == "__main__":
    main()
