"""Shared data contracts. Every module reads and writes these types.

Changing a schema? Open a PR, bump SCHEMA_VERSION, update fixtures/, and tag all three teammates.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "0.1"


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


class PaperRecord(PaperExtraction):
    paper_id: str
    abstract_only: bool = False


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


class ArchitectureExtraction(BaseModel):
    """What the LLM returns for one paper (architecture pass)."""
    nodes: list[ArchNode]
    edges: list[ArchEdge]
    repeated_block: list[str] = Field(default=[], description="node ids repeated N times")
    num_layers: Optional[int] = None
    pos_encoding: Optional[str] = None
    reported_param_count: Optional[int] = None


class ArchitectureGraph(ArchitectureExtraction):
    paper_id: str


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
