"""Load sample data so UI and evals work before the real pipeline does."""
import json
from pathlib import Path

from app.schemas import ArchitectureGraph, GapCard, PaperMeta, PaperRecord

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def papers() -> list[PaperMeta]:
    return [PaperMeta(**p) for p in _load("papers.json")]


def records() -> list[PaperRecord]:
    return [PaperRecord(**r) for r in _load("records.json")]


def arch_graphs() -> list[ArchitectureGraph]:
    return [ArchitectureGraph(**g) for g in _load("arch_graphs.json")]


def gap_cards() -> list[GapCard]:
    return [GapCard(**g) for g in _load("gap_cards.json")]


def arch_graphs_kv() -> list[ArchitectureGraph]:
    """KV-cache architecture samples for 6 real papers (hand-drawn approximations, see _note)."""
    return [ArchitectureGraph(**g) for g in _load("arch_graphs_kv.json")]


def hf_configs() -> dict:
    path = FIXTURES.parent / "evals" / "hf_configs.json"
    return json.loads(path.read_text(encoding="utf-8"))


def topic_schema_kv() -> dict:
    """Sample schema-agent answer for the 4 fixture papers (replayed offline; see _note)."""
    return _load("topic_schema_kv.json")


def paper_facets_kv() -> dict:
    """Synthetic facet answers per fixture paper ({"by_paper": {id: FacetExtraction}})."""
    return _load("paper_facets_kv.json")


def gap_draft() -> dict:
    """Fixed gap-card draft replayed offline for every candidate (cites evidence item 0)."""
    return {"claim": "Synthetic gap claim for offline runs (not real model output).",
            "feasibility": "Synthetic.", "evidence_idx": [0]}


def replay_canned() -> dict:
    """Every fixed answer the offline ReplayProvider needs for a full --fixtures run
    (output schema class name -> answer). All synthetic, not real model output."""
    return {
        "ProposedSchema": topic_schema_kv(),
        "FacetExtraction": paper_facets_kv(),
        "GapDraft": gap_draft(),
        "DatasetVerdicts": {"verdicts": [{"index": 0, "verdict": "used", "reason": "synthetic"}]},
        "JudgeVerdict": {"verdict": "supported", "reason": "synthetic"},
        "BaselineGaps": {"gaps": [{"claim": "Synthetic baseline gap A.", "why": "synthetic"},
                                  {"claim": "Synthetic baseline gap B.", "why": "synthetic"}]},
    }
