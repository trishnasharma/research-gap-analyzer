"""Autonomous pipeline orchestrator (owner: Person C). Design: docs/agent-design.md.

Runs the stages in order with no human step:

    1 parse       per paper  load ParsedPaper (A's `python -m app.ingest.run` writes data/parsed/)
    2 schema      once       topic schema agent (app/schema_agent.py)
    3 extract     per paper  text pass + architecture pass (B)
    4 verify      per paper  drop items whose quote is not in the paper [LLM check: C18]
    3b facets     per paper  fill the schema's facets, checked (app/facet_extract.py)
    5 normalize   once       canonical names (A's synonym table)
    6 compare     once       coverage matrix (B)
    7 gap_check   once       re-search empty cells (A)                needs --search (network)
    8 synthesize  once       gap cards (B)
    9 judge       once       faithfulness check, different model     [placeholder until C19]

Per-paper stages run in parallel threads. Every stage's output is saved under
data/runs/<run_id>/, so re-running with the same --run-id skips finished work (no paying twice).
A stage whose module is not implemented yet is marked "skipped" and its input passes through,
so the run always reaches the end. One paper failing never stops the others.

    python -m app.orchestrator --fixtures                      # offline, no API key
    python -m app.orchestrator --parsed-dir data/parsed                 # dev tier: Haiku for every role
    python -m app.orchestrator --parsed-dir data/parsed --tier final    # final tier: Sonnet (judge: Opus)
    python -m app.orchestrator --parsed-dir data/parsed --run-id kv-1 --redo extract
    python -m app.orchestrator --topic spec-decoding            # a registered topic: its parsed_dir is the default
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel

from app.analyze import coverage
from app.extract import arch_pass, text_pass
from app.extract.quote_check import is_grounded
from app.providers.base import LLMProvider, LLMResult, T
from app.judge import judge_all
from app.verify_llm import check_datasets
from app.facet_extract import PaperFacets, coverage_by_facet, extract_facets
from app.schema_agent import TopicSchema, propose_schema
from app.schemas import ArchitectureGraph, CoverageCell, GapCard, Item, ParsedPaper, PaperRecord
from app.topics import TOPICS, Topic, find_topic

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "data" / "runs"
STAGES = ["parse", "schema", "extract", "verify", "facets", "normalize", "compare", "gap_check", "synthesize", "judge", "baseline"]
ITEM_FIELDS = ["methods", "datasets", "tasks", "metrics", "results", "limitations", "future_work"]

# USD per 1M tokens (input, output), from docs/architecture.md (checked 2026-11-20). Re-check before reporting.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


DEFAULT_TOPIC = TOPICS["kv-cache"]


def resolve_topic(topic: Optional[str]) -> Topic:
    """The registry entry for a slug, name or alias (app/topics.py). An empty topic means the default
    (KV cache); an unknown string still works, as a generic topic with no KV profile whose prompts use
    the string itself."""
    if not topic or not topic.strip():
        return DEFAULT_TOPIC
    found = find_topic(topic)
    if found:
        return found
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-") or "topic"
    return Topic(slug=slug, name=topic.strip(), description="", field_phrase=topic.strip())


class StageSkipped(Exception):
    """Raised by a stage whose module is not implemented (or not enabled) yet."""


# ---------- run state saved between stages (internal to the orchestrator, not a team contract) ----------

class ExtractedPaper(BaseModel):
    record: PaperRecord
    arch: Optional[ArchitectureGraph] = None
    notes: list[str] = []


class VerifiedPaper(ExtractedPaper):
    kept: int = 0
    dropped: list[dict] = []          # {"field", "value", "quote", "reason"}
    flags: list[dict] = []            # kept but low confidence (second model said "unclear")


# ---------- usage metering ----------

@dataclass
class UsageLog:
    path: Path
    rows: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, stage: str, paper_id: Optional[str], result: LLMResult) -> None:
        price_in, price_out = PRICES.get(result.model, (0.0, 0.0))
        row = {"stage": stage, "paper_id": paper_id, "model": result.model,
               "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
               "latency_ms": result.latency_ms,
               "cost_usd": round((result.input_tokens * price_in + result.output_tokens * price_out) / 1e6, 6)}
        with self.lock:
            self.rows.append(row)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    def totals(self) -> dict:
        return {"calls": len(self.rows),
                "input_tokens": sum(r["input_tokens"] for r in self.rows),
                "output_tokens": sum(r["output_tokens"] for r in self.rows),
                "cost_usd": round(sum(r["cost_usd"] for r in self.rows), 4)}


class MeteredProvider:
    """Wraps a provider so every call is logged with its stage and paper."""

    def __init__(self, inner: LLMProvider, log: UsageLog, stage: str, paper_id: Optional[str] = None):
        self.inner, self.log, self.stage, self.paper_id = inner, log, stage, paper_id

    @property
    def model(self) -> str:
        return getattr(self.inner, "model", "")

    def extract(self, system: str, user: str, schema: type[T], **kw) -> tuple[T, LLMResult]:
        out, result = self.inner.extract(system, user, schema, **kw)   # effort=, images= (B's provider)
        self.log.add(self.stage, self.paper_id, result)
        return out, result


# ---------- context and caching ----------

@dataclass
class RunContext:
    run_dir: Path
    provider: LLMProvider
    usage: UsageLog
    topic: str = ""
    providers: dict[str, LLMProvider] = field(default_factory=dict)   # role -> provider (see ROLE_OF)
    tier: str = "dev"
    models: dict[str, str] = field(default_factory=dict)              # role -> model id, for the manifest
    search: bool = False                       # allow network search in gap_check
    hf_lookup: bool = False                    # architecture pass may fetch base-model configs from Hugging Face
    searches: Optional[list] = None            # gap_check search functions (default: A's S2 + OpenAlex); tests pass stubs
    concurrency: int = 4
    schema_samples: int = 1                    # >1: ask the schema agent N times, keep the consensus
    redo: set[str] = field(default_factory=set)
    status: dict[str, dict] = field(default_factory=dict)

    @property
    def topic_info(self) -> Topic:
        """ctx.topic resolved against the topic registry (see resolve_topic)."""
        return resolve_topic(self.topic)

    def metered(self, stage: str, paper_id: Optional[str] = None) -> MeteredProvider:
        role = ROLE_OF.get(stage, "extract")
        return MeteredProvider(self.providers.get(role, self.provider), self.usage, stage, paper_id)


# Which model role each LLM-calling stage uses (models per role: app.config.MODEL_TIERS).
ROLE_OF = {"schema": "schema", "extract": "extract", "extract_arch": "extract", "facets": "extract",
           "verify": "verify",
           "synthesize": "synthesize", "judge": "judge", "baseline": "synthesize"}


class RunConfigMismatch(RuntimeError):
    """The run folder was made with other models; mixing them would silently blend results."""


def check_manifest(ctx: "RunContext") -> None:
    """Write run.json (tier + models). Refuse to reuse a folder made with other models,
    unless every LLM stage is being redone (--redo schema or earlier)."""
    path = ctx.run_dir / "run.json"
    manifest = {"tier": ctx.tier, "models": ctx.models, "topic": ctx.topic}
    if path.exists():
        old = _read(path)
        changed = old.get("models") != ctx.models or old.get("tier") != ctx.tier
        if changed and "schema" not in ctx.redo:
            raise RunConfigMismatch(
                f"{ctx.run_dir} was run with tier {old.get('tier')!r} {old.get('models')}; this run uses "
                f"tier {ctx.tier!r} {ctx.models}. Use a new --run-id, or --redo schema to redo every LLM stage.")
    _write(path, manifest)


def safe_name(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id)


def _dump(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, list):
        return [_dump(o) for o in obj]
    if isinstance(obj, dict):
        return {k: _dump(v) for k, v in obj.items()}
    return obj


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_dump(obj), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)                          # atomic: a crash never leaves half a file


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


async def per_paper(ctx: RunContext, stage: str, fn: Callable[[Any, str], BaseModel],
                    inputs: dict[str, Any], model: type[BaseModel]) -> dict[str, BaseModel]:
    """Run fn(input, paper_id) for every paper in parallel threads, with per-paper caching and errors."""
    out_dir = ctx.run_dir / stage
    sem = asyncio.Semaphore(ctx.concurrency)
    counts = {"done": 0, "cached": 0, "failed": 0}
    errors: dict[str, str] = {}
    start = time.perf_counter()

    async def one(pid: str, value: Any):
        path = out_dir / f"{safe_name(pid)}.json"
        if path.exists() and stage not in ctx.redo:
            counts["cached"] += 1
            return pid, model(**_read(path))
        async with sem:
            try:
                result = await asyncio.to_thread(fn, value, pid)
            except Exception as e:             # one paper failing must not stop the run
                counts["failed"] += 1
                errors[pid] = f"{type(e).__name__}: {e}"
                return pid, None
        _write(path, result)
        counts["done"] += 1
        return pid, result

    pairs = await asyncio.gather(*(one(pid, v) for pid, v in inputs.items()))
    if errors:
        _write(ctx.run_dir / f"{stage}_errors.json", errors)
    ctx.status[stage] = {"status": "failed" if counts["failed"] == len(inputs) and inputs else "ok",
                         **counts, "seconds": round(time.perf_counter() - start, 2),
                         **({"errors": errors} if errors else {})}
    return {pid: r for pid, r in pairs if r is not None}


def once(ctx: RunContext, stage: str, fn: Callable[[], Any], load: Callable[[Any], Any],
         fallback: Any) -> Any:
    """Run a whole-corpus stage once, cached in <stage>.json. StageSkipped -> pass `fallback` through."""
    path = ctx.run_dir / f"{stage}.json"
    if path.exists() and stage not in ctx.redo:
        data = _read(path)
        if not data.get("skipped"):            # skipped stages are retried: the module may exist now
            ctx.status[stage] = {"status": "cached"}
            return load(data["output"])
    start = time.perf_counter()
    try:
        result = fn()
    except (StageSkipped, NotImplementedError) as e:
        reason = str(e) or "not implemented yet"
        ctx.status[stage] = {"status": "skipped", "reason": reason}
        _write(path, {"skipped": True, "reason": reason})
        return fallback
    _write(path, {"output": result})
    ctx.status[stage] = {"status": "ok", "seconds": round(time.perf_counter() - start, 2)}
    return result


# ---------- stages ----------

def full_text(paper: ParsedPaper) -> str:
    return "\n\n".join(paper.sections.values())


def abstract_of(paper: ParsedPaper) -> str:
    return paper.sections.get("abstract") or full_text(paper)[:1500]


def stage_schema(ctx: RunContext, papers: dict[str, ParsedPaper]) -> TopicSchema:
    if not papers:
        raise StageSkipped("no papers")
    abstracts = {pid: abstract_of(p) for pid, p in papers.items()}
    t = ctx.topic_info
    return propose_schema(ctx.topic or t.name, abstracts, ctx.metered("schema"), samples=ctx.schema_samples,
                          seed_axes=t.seed_axes)


def stage_extract(ctx: RunContext, paper: ParsedPaper, pid: str) -> ExtractedPaper:
    topic = ctx.topic_info
    record = text_pass.run(paper, ctx.metered("extract", pid), out_dir=None, topic=topic)
    notes = []
    try:
        from app.extract import hf_config
        lookup = lambda name, repo: hf_config.lookup(name, repo, allow_network=ctx.hf_lookup)
        arch = arch_pass.run(paper, ctx.metered("extract_arch", pid), out_dir=None, lookup=lookup, topic=topic)
    except NotImplementedError:
        arch, notes = None, ["architecture pass not implemented yet"]
    return ExtractedPaper(record=record, arch=arch, notes=notes)


def verify_quotes(paper: ParsedPaper, extracted: ExtractedPaper) -> VerifiedPaper:
    """Deterministic part of the verifier: every kept item's quote must be in the paper text."""
    text = full_text(paper)
    record = extracted.record.model_copy(deep=True)
    dropped, kept = [], 0

    def check(field_name: str, item: Item) -> bool:
        if item.evidence.quote and is_grounded(item.evidence.quote, text):
            return True
        dropped.append({"field": field_name, "value": item.value, "quote": item.evidence.quote,
                        "reason": "quote not found in paper" if item.evidence.quote else "no quote"})
        return False

    for f in ITEM_FIELDS:
        items = [it for it in getattr(record, f) if check(f, it)]
        kept += len(items)
        setattr(record, f, items)
    if record.research_question and not check("research_question", record.research_question):
        record.research_question = None
    elif record.research_question:
        kept += 1
    return VerifiedPaper(record=record, arch=extracted.arch, notes=extracted.notes, kept=kept, dropped=dropped)


def stage_verify(ctx: RunContext, paper: ParsedPaper, extracted: ExtractedPaper, pid: str) -> VerifiedPaper:
    """Quote check, then a second model's "used in experiments or only cited?" on each dataset (C18)."""
    v = verify_quotes(paper, extracted)
    try:
        record, dropped, flags = check_datasets(paper, v.record, ctx.metered("verify", pid))
    except NotImplementedError:          # offline provider without a canned answer
        return v.model_copy(update={"notes": v.notes + ["second-opinion check not run"]})
    except Exception as e:               # the check is extra safety: never lose a quote-checked paper
        return v.model_copy(update={"notes": v.notes + [f"second-opinion check failed: {type(e).__name__}: {e}"]})
    return v.model_copy(update={"record": record, "kept": v.kept - len(dropped),
                                "dropped": v.dropped + dropped, "flags": flags})


METHOD_SUFFIX = r"(decoding|method|algorithm|framework|approach)"


def spelling_key(value: str, field: str = "") -> str:
    """Comparable form of a name: letters and digits only, a bracketed part dropped ("Speculative decoding
    (SD)", "Lookahead (Lade)"), and for methods a generic last word ("Lookahead Decoding" -> "lookahead")."""
    import re
    base = re.sub(r"\s*\([^)]*\)", "", value).strip() or value
    k = re.sub(r"[^a-z0-9]+", "", base.lower())
    if field == "methods":
        short = re.sub(METHOD_SUFFIX + "$", "", k)
        k = short if len(short) >= 3 else k
    return k or value


def unify_spellings(records: list[PaperRecord], fields=("methods", "datasets", "tasks", "metrics")) -> list[PaperRecord]:
    """Names the synonym table doesn't know stay as each paper wrote them, so "GSM8K" and "GSM8k" were two
    matrix rows. Across the corpus, spellings with the same `spelling_key` become one name: the most common
    spelling, preferring one that is not all capitals (ties: alphabetical). Duplicates inside a record are merged."""
    from collections import Counter
    shouting = lambda v: v.isupper() and " " in v
    out = [r.model_copy(deep=True) for r in records]
    for f in fields:
        counts = Counter(it.value for r in out for it in getattr(r, f))
        best: dict[str, str] = {}
        for value, n in sorted(counts.items(), key=lambda x: (shouting(x[0]), -x[1], x[0])):
            best.setdefault(spelling_key(value, f), value)
        for r in out:
            seen = {}
            for it in getattr(r, f):
                it.value = best.get(spelling_key(it.value, f), it.value)
                seen.setdefault(it.value, it)
            setattr(r, f, list(seen.values()))
    return out


def stage_normalize(records: list[PaperRecord]) -> list[PaperRecord]:
    from app.normalize import synonyms
    if hasattr(synonyms, "normalize_record"):          # A's full version
        return unify_spellings([synonyms.normalize_record(r) for r in records])
    out = []
    for r in records:
        r = r.model_copy(deep=True)
        for f, etype in (("methods", "method"), ("datasets", "dataset")):
            for it in getattr(r, f):
                it.value = synonyms.canonicalize(it.value, etype)
        out.append(r)
    return unify_spellings(out)


def stage_compare(records: list[PaperRecord], facets: dict[str, PaperFacets],
                  schema: Optional[TopicSchema]) -> dict[str, list[CoverageCell]]:
    """B's matrices (technique x dataset / context / base model) plus technique x each category facet."""
    matrices = coverage.build_all(records) if hasattr(coverage, "build_all") else {
        "technique_x_dataset": coverage.build(records)}
    if hasattr(coverage, "build_matrix") and schema:
        for f in schema.facets:
            if f.value_type != "category":
                continue
            col = lambda r, _canon, name=f.name: {i.value for i in facets[r.paper_id].facets.get(name, [])} \
                if r.paper_id in facets else set()
            matrices[f"technique_x_{f.name}"] = coverage.build_matrix(records, col)
    return matrices


def stage_gap_check(ctx: RunContext, cells: list[CoverageCell], corpus_ids: list[str] = ()) -> list[CoverageCell]:
    if not ctx.search:
        raise StageSkipped("network search off (pass --search)")
    from app.analyze import verify_cells
    if not hasattr(verify_cells, "verify_all"):
        raise StageSkipped("verify_cells not implemented on this branch")
    # context keeps ambiguous names ("H2O") on topic; a hit on a paper we already have = extraction miss
    kw = {"context": ctx.topic, "corpus_ids": list(corpus_ids)}
    if ctx.searches is not None:
        kw["searches"] = ctx.searches
    labeled, _evidence = verify_cells.verify_all(cells, out_path=ctx.run_dir / "verifications.json", **kw)
    return labeled


def stage_synthesize(ctx: RunContext, records: list[PaperRecord], cells: list[CoverageCell]) -> list[GapCard]:
    from app.synthesize import gap_cards
    return gap_cards.generate(records, cells, ctx.metered("synthesize"))


def stage_judge(ctx: RunContext, cards: list[GapCard], papers: dict[str, ParsedPaper]) -> list[GapCard]:
    if not cards:
        raise StageSkipped("no gap cards to judge")
    kept, report = judge_all(cards, ctx.metered("judge"), papers)
    _write(ctx.run_dir / "judge_report.json", report)
    return kept


def stage_baseline(ctx: RunContext, papers: dict[str, ParsedPaper]) -> list[str]:
    """Single-prompt baseline on the same papers (B's module), for the comparison in the report."""
    from app.synthesize import baseline_single_prompt as bl
    if not hasattr(bl, "build_prompt"):
        raise StageSkipped("baseline not implemented on this branch")
    abstracts = [f"{pid}\n{abstract_of(p)}" for pid, p in sorted(papers.items())]
    t = ctx.topic_info        # the KV topic keeps the baseline's original wording
    return bl.run(abstracts, ctx.metered("baseline"), out_path=ctx.run_dir / "baseline_full.json",  # keeps each gap's reason
                  topic=None if t.kv_profile else t.field_phrase)


# ---------- the run ----------

# What each stage reads. Redoing a stage redoes everything downstream of it, and nothing else
# (e.g. redoing extract leaves facets and the baseline cached: no paying twice).
# extract lists schema because --redo schema is documented as "redo every LLM stage".
DEPENDS = {"parse": [], "schema": ["parse"], "extract": ["parse", "schema"], "verify": ["extract"],
           "facets": ["parse", "schema"], "normalize": ["verify"], "compare": ["normalize", "facets"],
           "gap_check": ["compare"], "synthesize": ["gap_check", "normalize"], "judge": ["synthesize"],
           "baseline": ["parse", "schema"]}


def expand_redo(stages: set[str]) -> set[str]:
    out, changed = set(stages), True
    while changed:
        new = {s for s, deps in DEPENDS.items() if s not in out and out & set(deps)}
        out |= new
        changed = bool(new)
    return out


async def run(ctx: RunContext, parsed: dict[str, ParsedPaper]) -> dict:
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    ctx.redo = expand_redo(ctx.redo)
    check_manifest(ctx)
    started = datetime.now().isoformat(timespec="seconds")

    # 1 parse: inputs are already ParsedPapers; save them so the run folder is self-contained.
    papers = await per_paper(ctx, "parse", lambda p, _pid: p, parsed, ParsedPaper)

    # 2 schema agent: comparison axes for this topic (used by facet extraction, next step).
    schema = once(ctx, "schema", lambda: stage_schema(ctx, papers), lambda d: TopicSchema(**d), None)

    # 3 extract, 4 verify (per paper, parallel)
    extracted = await per_paper(ctx, "extract", lambda p, pid: stage_extract(ctx, p, pid), papers, ExtractedPaper)
    verified = await per_paper(ctx, "verify", lambda e, pid: stage_verify(ctx, papers[pid], e, pid),
                               extracted, VerifiedPaper)
    records = [verified[pid].record for pid in sorted(verified)]

    # 3b facets: fill the schema agent's axes per paper (checked against schema and text)
    if schema and schema.facets:
        facets = await per_paper(ctx, "facets", lambda p, pid: extract_facets(p, schema, ctx.metered("facets", pid)),
                                 papers, PaperFacets)
    else:
        facets = {}
        ctx.status["facets"] = {"status": "skipped", "reason": "no topic schema"}

    # 5-9 across papers
    to_records = lambda d: [PaperRecord(**r) for r in d]
    to_cells = lambda d: [CoverageCell(**c) for c in d]
    to_cards = lambda d: [GapCard(**c) for c in d]
    records = once(ctx, "normalize", lambda: stage_normalize(records), to_records, records)
    to_matrices = lambda d: {k: to_cells(v) for k, v in d.items()}
    matrices = once(ctx, "compare", lambda: stage_compare(records, facets, schema), to_matrices, {})
    cells = matrices.get("technique_x_dataset", [])
    cells = once(ctx, "gap_check", lambda: stage_gap_check(ctx, cells, list(papers)), to_cells, cells)
    cards = once(ctx, "synthesize", lambda: stage_synthesize(ctx, records, cells), to_cards, [])
    cards = once(ctx, "judge", lambda: stage_judge(ctx, cards, papers), to_cards, cards)
    baseline = once(ctx, "baseline", lambda: stage_baseline(ctx, papers), list, [])

    drops = sum(len(v.dropped) for v in verified.values())
    kept = sum(v.kept for v in verified.values())
    summary = {
        "run_dir": str(ctx.run_dir), "topic": ctx.topic, "topic_slug": ctx.topic_info.slug, "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "papers_in": len(parsed), "records_out": len(records), "cells": len(cells),
        "empty_cells": sum(1 for c in cells if not c.paper_ids), "gap_cards": len(cards),
        "matrices": {k: len(v) for k, v in matrices.items()},
        "verifier_flags": sum(len(v.flags) for v in verified.values()),
        "baseline_gaps": len(baseline),
        "facets": [f.name for f in schema.facets] if schema else [],
        "facet_coverage": coverage_by_facet(list(facets.values())),
        "facet_items_dropped": sum(len(f.dropped) for f in facets.values()),
        "grounded_pct": round(100 * kept / (kept + drops), 1) if kept + drops else None,
        "items_dropped": drops, "stages": {s: ctx.status.get(s, {}) for s in STAGES},
        "tier": ctx.tier, "models": ctx.models, "usage": ctx.usage.totals(),
    }
    _write(ctx.run_dir / "summary.json", summary)
    return summary


def fixture_papers() -> dict[str, ParsedPaper]:
    """ParsedPapers rebuilt from fixtures/: each section holds the sentences quoted from it."""
    from app import fixtures
    abstracts = {p.paper_id: p.abstract or "" for p in fixtures.papers()}
    out = {}
    for r in fixtures.records():
        sections: dict[str, list[str]] = {"abstract": [f"Paper id: {r.paper_id}.", abstracts.get(r.paper_id, "")]}
        items = ([r.research_question] if r.research_question else []) + [
            it for f in ITEM_FIELDS for it in getattr(r, f)] + (r.kv.base_models if r.kv else [])
        for it in items:
            sections.setdefault(it.evidence.section, []).append(it.evidence.quote)
        out[r.paper_id] = ParsedPaper(paper_id=r.paper_id,
                                      sections={k: " ".join(v) for k, v in sections.items()})
    return out


def load_parsed_dir(path: Path, limit: Optional[int] = None) -> dict[str, ParsedPaper]:
    papers = [ParsedPaper(**_read(f)) for f in sorted(path.glob("*.json"))]
    return {p.paper_id: p for p in papers[:limit]}


def print_summary(s: dict) -> None:
    print(f"\nRun folder: {s['run_dir']}")
    print(f"Tier: {s['tier']}  models: " + ", ".join(f"{r}={m}" for r, m in s["models"].items()))
    for name in STAGES:
        st = s["stages"].get(name, {})
        detail = ", ".join(f"{k} {v}" for k, v in st.items() if k in ("done", "cached", "failed"))
        reason = st.get("reason", "")
        print(f"  {STAGES.index(name) + 1:>2} {name:<11} {st.get('status', '-'):<8} {detail or reason}")
    print(f"Papers {s['papers_in']} -> records {s['records_out']}; cells {s['cells']} "
          f"({s['empty_cells']} empty); gap cards {s['gap_cards']} (after judge); baseline gaps {s['baseline_gaps']}")
    print("Matrices: " + ", ".join(f"{k} ({n} cells)" for k, n in s["matrices"].items()))
    print(f"Verifier: {s['verifier_flags']} datasets flagged unclear by the second model")
    print(f"Schema facets: {', '.join(s['facets']) or '-'}")
    if s.get("facet_coverage"):
        print("Facet coverage: " + ", ".join(f"{k} {v:.0%}" for k, v in s["facet_coverage"].items())
              + f" ({s['facet_items_dropped']} facet values dropped by checks)")
    print(f"Grounded quotes: {s['grounded_pct']}% ({s['items_dropped']} items dropped)")
    u = s["usage"]
    print(f"LLM calls {u['calls']}, tokens in/out {u['input_tokens']}/{u['output_tokens']}, est. cost ${u['cost_usd']}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--fixtures", action="store_true", help="offline run on fixtures/ with a replay provider")
    src.add_argument("--parsed-dir", type=Path,
                     help="folder of ParsedPaper JSON (default: the topic's parsed_dir in app/topics.py)")
    ap.add_argument("--topic", default=None,
                    help="topic slug, name or alias from app/topics.py, or any other topic string "
                         "(default: KV cache compression)")
    ap.add_argument("--topic-slug", choices=sorted(TOPICS), help="pick a registered topic by slug")
    ap.add_argument("--run-id", help="reuse a run folder to resume (default: timestamp)")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--redo", nargs="*", default=[], choices=STAGES, help="ignore the cache for these stages")
    ap.add_argument("--search", action="store_true", help="let gap_check search Semantic Scholar / OpenAlex")
    ap.add_argument("--no-hf", action="store_true",
                    help="don't fetch base-model configs from Hugging Face (repo reference + cache only)")
    ap.add_argument("--schema-samples", type=int, default=1,
                    help="ask the schema agent N times and keep facets most samples agree on")
    ap.add_argument("--tier", choices=["dev", "final"], default="dev",
                    help="dev: Haiku for all base runs (default); final: Sonnet for the report run")
    ap.add_argument("--model", help="use this one model for every role (overrides --tier)")
    args = ap.parse_args(argv)
    if args.topic_slug and args.topic and find_topic(args.topic) is not TOPICS[args.topic_slug]:
        ap.error(f"--topic {args.topic!r} and --topic-slug {args.topic_slug!r} name different topics")
    topic = TOPICS[args.topic_slug] if args.topic_slug else resolve_topic(args.topic)
    # a registered topic is recorded by its name (find_topic maps it back); any other string as given
    topic_str = topic.name if args.topic_slug or not args.topic or find_topic(args.topic) else args.topic.strip()
    if not args.fixtures and args.parsed_dir is None:
        if not topic.parsed_dir:
            ap.error(f"--parsed-dir is required: topic {topic.name!r} has no default parsed_dir")
        args.parsed_dir = ROOT / topic.parsed_dir

    from app.config import MODEL_TIERS
    models = {role: args.model for role in MODEL_TIERS[args.tier]} if args.model else dict(MODEL_TIERS[args.tier])
    if args.fixtures:
        from app import fixtures
        from app.providers.replay_provider import ReplayProvider
        parsed = fixture_papers()
        provider = ReplayProvider(fixtures.records(), canned=fixtures.replay_canned())
        models = {role: "replay" for role in models}
        providers = {role: provider for role in models}
    else:
        from app.providers.anthropic_provider import AnthropicProvider
        parsed = load_parsed_dir(args.parsed_dir, args.limit)
        clients = {m: AnthropicProvider(m) for m in set(models.values())}   # one client per model
        providers = {role: clients[m] for role, m in models.items()}
        provider = providers["extract"]

    run_id = args.run_id or f"{args.tier}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(run_dir=run_dir, provider=provider, usage=UsageLog(run_dir / "usage.jsonl"),
                     topic=topic_str, providers=providers, tier=args.tier, models=models,
                     search=args.search, hf_lookup=not args.fixtures and not args.no_hf,
                     concurrency=args.concurrency, redo=set(args.redo),
                     schema_samples=args.schema_samples)
    try:
        summary = asyncio.run(run(ctx, parsed))
    except RunConfigMismatch as e:
        print(f"error: {e}")
        return 2
    print_summary(summary)
    try:                                       # free: scores the run against the golden set for the dashboard
        from evals.run_folder_eval import evaluate_run
        # Paraphrase matching for the free-text F1 uses the judge's model (not the extractor's).
        evaluate_run(run_dir, provider=None if args.fixtures else providers["judge"])
        print(f"Eval: {run_dir / 'evals.json'} (python -m evals.run_folder_eval {run_dir} to print it)")
    except Exception as e:                     # an eval problem must never fail a finished run
        print(f"Eval skipped: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
