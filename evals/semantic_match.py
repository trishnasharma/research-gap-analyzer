"""Paraphrase-aware matching for the free-text fields (owner: Person C).

String similarity can't tell that "accuracy comparable to the full KV cache with a 20% budget" and
"H2O with less than 20% KV cache budget achieves comparable performance as full KV embeddings" are
the same finding. For the fields in SEMANTIC_FIELDS, after the exact/fuzzy pass, a model pairs the
remaining predicted and gold items that state the same thing.

- One call per paper (all fields at once), through app/providers (any LLMProvider).
- Pairs are one-to-one per field; indices are checked in code.
- Answers are cached on disk by a hash of the inputs, so re-scoring a run is free and repeatable.
- Without a provider (no API key, tests) nothing is called and only exact/fuzzy pairs count.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from evals.metrics import dedup

SEMANTIC_FIELDS = ("research_question", "tasks", "results", "limitations", "future_work")

SYSTEM = (
    "You compare information extracted from a research paper with a hand-labeled answer key.\n"
    "For each field, pair a PREDICTED item with a GOLD item when they state the same thing: the same "
    "research question, task, finding, limitation or future direction. Wording, order and level of detail may "
    "differ. Numbers, model names and dataset names must not conflict. If a predicted item covers a gold "
    "item's main point, pair them even if one has extra detail. Do not pair items that only share a topic.\n"
    "Each gold item and each predicted item can be used at most once per field. Leave items unpaired "
    "when unsure. Use the indices shown."
)


class Pair(BaseModel):
    field: str
    gold: int
    pred: int


class Pairs(BaseModel):
    pairs: list[Pair]


def build_prompt(pred: dict[str, list[str]], gold: dict[str, list[str]]) -> str:
    parts = []
    for f in SEMANTIC_FIELDS:
        if not pred.get(f) or not gold.get(f):
            continue
        parts.append(f"## {f}\nGOLD:\n" + "\n".join(f"  [{i}] {v}" for i, v in enumerate(gold[f]))
                     + "\nPREDICTED:\n" + "\n".join(f"  [{i}] {v}" for i, v in enumerate(pred[f])))
    return "\n\n".join(parts)


def clean(pairs: list[Pair], pred: dict[str, list[str]], gold: dict[str, list[str]]) -> dict[str, list[tuple[int, int]]]:
    """Drop out-of-range indices and repeats, keeping the first use of each item."""
    out: dict[str, list[tuple[int, int]]] = {}
    used: set[tuple[str, str, int]] = set()
    for p in pairs:
        if p.field not in SEMANTIC_FIELDS:
            continue
        if not (0 <= p.pred < len(pred.get(p.field, [])) and 0 <= p.gold < len(gold.get(p.field, []))):
            continue
        if (p.field, "p", p.pred) in used or (p.field, "g", p.gold) in used:
            continue
        used |= {(p.field, "p", p.pred), (p.field, "g", p.gold)}
        out.setdefault(p.field, []).append((p.pred, p.gold))
    return out


class SemanticMatcher:
    def __init__(self, provider=None, cache_dir: Optional[Path] = None):
        self.provider = provider
        self.cache_dir = cache_dir
        self.calls = 0
        self.cost_usd = 0.0

    def match(self, pred: dict[str, list[str]], gold: dict[str, list[str]]) -> dict[str, list[tuple[int, int]]]:
        """pred / gold: field -> values, already deduplicated with metrics.dedup (indices refer to those)."""
        prompt = build_prompt(pred, gold)
        if not prompt:
            return {}
        digest = hashlib.sha256((SYSTEM + prompt).encode()).hexdigest()[:16]
        cached = self.cache_dir / f"{digest}.json" if self.cache_dir else None
        if cached and cached.exists():
            return clean([Pair(**p) for p in json.loads(cached.read_text(encoding="utf-8"))], pred, gold)
        if self.provider is None:
            return {}
        answer, usage = self.provider.extract(SYSTEM, prompt, Pairs, effort="low")
        self.calls += 1
        self.cost_usd += usage.cost_usd or 0.0
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps([p.model_dump() for p in answer.pairs], indent=1), encoding="utf-8")
        return clean(answer.pairs, pred, gold)


def values_for(record, skip_needs_review: bool = False) -> dict[str, list[str]]:
    from evals.metrics import _values
    return {f: dedup(_values(record, f, skip_needs_review)) for f in SEMANTIC_FIELDS}
