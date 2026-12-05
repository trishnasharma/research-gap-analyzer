"""Shared data contracts. Every module reads and writes these types.

Changing a schema? Open a PR, bump SCHEMA_VERSION, update fixtures/, and tag all three teammates.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.1"   # 1.1: topic facets + Item.confidence (docs/schema-change-proposal.md)


# ---------- Ingest (Person A) ----------
class PaperMeta(BaseModel):
    paper_id: str = Field(description='Stable id, e.g. "arxiv:2306.14048"')
    title: str
    year: Optional[int] = None
    venue: Optional[str] = None
    arxiv_id: Optional[str] = None
    s2_id: Optional[str] = None
    abstract: Optional[str] = None
    pdf_path: Optional[str] = None
    abstract_only: bool = False


# ---------- Parse (Person A) ----------
class ParsedPaper(BaseModel):
    paper_id: str
    sections: dict[str, str] = Field(description="section name -> text")
    figure_paths: list[str] = []
    tables: list[str] = []


# ---------- Extraction (Person B) ----------
class Evidence(BaseModel):
    quote: str = Field(description="Exact sentence copied from the paper")
    section: str = Field(description="Section the quote came from")


class Item(BaseModel):
    value: str
    evidence: Evidence
    confidence: Literal["high", "low"] = Field(
        default="high", description="'low' when the verifier's second model was unsure")


# ---------- Topic facets (Person C: schema agent + facet extraction) ----------

class FacetValue(BaseModel):
    value: str = Field(description="short canonical value, e.g. 'eviction'")
    paper_ids: list[str] = Field(description="ids of papers whose abstract shows this value")


class FacetSpec(BaseModel):
    """One comparison axis for a topic, proposed by the schema agent."""
    name: str = Field(description="snake_case, e.g. 'technique_family'")
    description: str = Field(description="one sentence: what this facet records for a paper")
    value_type: Literal["category", "number", "text"]
    unit: Optional[str] = Field(default=None, description="for numbers, e.g. 'tokens'")
    multi: bool = Field(default=True, description="can one paper have several values")
    allowed_values: list[FacetValue] = Field(default=[], description="for categories: 2-10 values")
    paper_ids: list[str] = Field(description="ids of papers whose abstract informs this facet")


class TopicSchema(BaseModel):
    """Validated output of the schema agent: the topic's comparison axes."""
    topic: str
    facets: list[FacetSpec]
    n_papers: int
    samples: int = 1
    validation_notes: list[str] = []


class PaperFacets(BaseModel):
    """Checked facet values for one paper."""
    paper_id: str
    facets: dict[str, list[Item]] = {}
    dropped: list[dict] = []          # {"facet", "value", "quote", "reason"}


class KVMethodProfile(BaseModel):
    """KV-cache-specific facts, one per paper (text pass). Enables technique x context / base-model matrices."""
    technique_family: list[
        Literal["eviction", "quantization", "merging", "low_rank",
                "sliding_window_sink", "offloading", "architectural", "other"]
    ] = []
    granularity: list[Literal["token", "head", "layer", "channel", "block"]] = []
    training_free: Optional[bool] = None
    compression_ratio: Optional[str] = Field(default=None, description='e.g. "20% budget", "2-bit"')
    base_models: list[Item] = Field(default=[], description="e.g. Llama-2-7B, Mistral-7B")
    max_context_tested: Optional[int] = Field(default=None, description="tokens")
    phase: list[Literal["prefill", "decode"]] = []


class PaperExtraction(BaseModel):
    """What the LLM returns for one paper (text pass)."""
    research_question: Optional[Item] = None
    methods: list[Item] = []
    datasets: list[Item] = []
    tasks: list[Item] = []
    metrics: list[Item] = []
    results: list[Item] = []
    limitations: list[Item] = []
    future_work: list[Item] = []
    kv: Optional[KVMethodProfile] = None


class PaperRecord(PaperExtraction):
    paper_id: str
    abstract_only: bool = False
    # provenance, filled by the text pass (extract-once cache key = pdf_hash + model + prompt_version + schema_version)
    model: str = ""
    prompt_version: str = ""
    schema_version: str = SCHEMA_VERSION
    grounded_pct: Optional[float] = Field(default=None, description="% of items whose quote was found in the text")
    dropped_ungrounded: int = 0


class ArchParam(BaseModel):
    key: str
    value: str


class ArchNode(BaseModel):
    id: str
    type: str = Field(description="e.g. embedding, attention, norm, ffn, head")
    params: list[ArchParam] = []


class ArchEdge(BaseModel):
    src: str
    dst: str


class BaseModelConfig(BaseModel):
    name: str
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_size: Optional[int] = None
    max_context: Optional[int] = None


class KVPlugin(BaseModel):
    """Where and how a method plugs into the base model's KV cache."""
    family: Optional[str] = None
    granularity: Optional[str] = None
    budget: Optional[str] = Field(default=None, description='e.g. "20%", "4-bit", "512 tokens"')
    phase: Optional[str] = None


class ArchitectureExtraction(BaseModel):
    """What the LLM returns for one paper (architecture pass)."""
    nodes: list[ArchNode] = []
    edges: list[ArchEdge] = []
    base_model: Optional[BaseModelConfig] = None
    kv_plugin: Optional[KVPlugin] = None
    reported_kv_memory_gb: Optional[float] = None
    repeated_block: list[str] = Field(default=[], description="node ids repeated N times")
    num_layers: Optional[int] = None
    pos_encoding: Optional[str] = None
    reported_param_count: Optional[int] = None


class ArchitectureGraph(ArchitectureExtraction):
    paper_id: str
    kv_memory_check: Optional[dict] = Field(default=None, description="output of extract.arch_pass.kv_memory_check")


# ---------- Coverage + verification (Persons A + B) ----------
class CellStatus(str, Enum):
    covered = "covered"
    unverified_empty = "unverified_empty"
    confirmed_empty = "confirmed_empty"
    retrieval_miss = "retrieval_miss"
    closed_later = "closed_later"


class CoverageCell(BaseModel):
    method: str
    dataset: str
    paper_ids: list[str] = []
    status: CellStatus


# ---------- Gap cards (Person B) ----------
class EvidenceRef(BaseModel):
    paper_id: str
    quote: str


class GapCard(BaseModel):
    gap_id: str
    claim: str
    gap_type: Literal["stated", "structural", "architecture", "temporal"]
    evidence: list[EvidenceRef]
    contradicting_paper_ids: list[str] = []
    confidence: float = Field(ge=0, le=1)
    feasibility: Optional[str] = None
    cells: list[tuple[str, str]] = Field(default=[], description="(method, dataset/column) the gap came from")
    verification: str = Field(default="unverified", description="mirrors CellStatus of the source cell, if any")
    model: str = ""
    prompt_version: str = ""
