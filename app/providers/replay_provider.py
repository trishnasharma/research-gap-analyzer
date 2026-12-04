"""Offline provider that replays fixtures (owner: Person C). No API key, no network.

Used by `python -m app.orchestrator --fixtures` and the tests. For a PaperExtraction request it
returns the fixture record whose evidence quotes all appear in the prompt text, so the replayed
output is grounded in the (fixture) paper the way a real model's output should be.
"""
from __future__ import annotations

from typing import Optional

from app.providers.base import LLMResult, T
from app.schemas import PaperExtraction, PaperRecord


def _quotes(record: PaperRecord) -> list[str]:
    items = ([record.research_question] if record.research_question else []) + [
        it for f in ("methods", "datasets", "tasks", "metrics", "results", "limitations", "future_work")
        for it in getattr(record, f)
    ]
    return [it.evidence.quote for it in items if it.evidence.quote]


class ReplayProvider:
    model = "replay"

    def __init__(self, records: list[PaperRecord], fail_on: Optional[set[str]] = None,
                 canned: Optional[dict[str, dict]] = None):
        self.records = records
        self.fail_on = fail_on or set()   # paper ids whose request should raise (for tests)
        self.canned = canned or {}        # output schema class name -> fixed answer (e.g. ProposedSchema)
        self.calls = 0

    def _usage(self, user: str, out) -> LLMResult:
        return LLMResult(output=out.model_dump(), input_tokens=len(user) // 4,
                         output_tokens=len(out.model_dump_json()) // 4, latency_ms=0, model=self.model)

    def extract(self, system: str, user: str, schema: type[T], **_kw) -> tuple[T, LLMResult]:
        self.calls += 1
        if schema.__name__ in self.canned:
            answer = self.canned[schema.__name__]
            if "by_paper" in answer:               # one answer per paper, picked by the id in the prompt
                pid = next((p for p in answer["by_paper"] if f"Paper id: {p}\n" in user), None)
                if pid is None:
                    raise LookupError(f"no canned {schema.__name__} for this paper")
                if pid in self.fail_on:
                    raise RuntimeError(f"simulated provider failure for {pid}")
                answer = answer["by_paper"][pid]
            out = schema(**{k: v for k, v in answer.items() if not k.startswith("_")})
            return out, self._usage(user, out)
        if schema is not PaperExtraction:
            raise NotImplementedError(f"ReplayProvider has no fixture for {schema.__name__}")
        # Fixture papers carry their id in the text (synthetic fixtures share sentences);
        # otherwise take the record with the most quotes found in the text.
        matches = [r for r in self.records if r.paper_id in user and all(q in user for q in _quotes(r))]
        matches = matches or [r for r in self.records if all(q in user for q in _quotes(r))]
        if not matches:
            raise LookupError("no fixture record matches this paper text")
        record = max(matches, key=lambda r: len(_quotes(r)))
        if record.paper_id in self.fail_on:
            raise RuntimeError(f"simulated provider failure for {record.paper_id}")
        out = PaperExtraction(**record.model_dump(exclude={"paper_id", "abstract_only"}))
        return out, self._usage(user, out)
