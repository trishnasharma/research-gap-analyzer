"""Pass 2: method section + experiment setup + architecture figure -> ArchitectureGraph.

Output = base model config + the KV plug-in (family, granularity, budget, phase), plus kv_memory_check().
Owner: Person B. See docs/WORKFLOW.md.
"""
import re
from pathlib import Path
from typing import Optional

from app.providers.base import LLMProvider
from app.schemas import ArchitectureExtraction, ArchitectureGraph, BaseModelConfig, KVPlugin, ParsedPaper

SYSTEM = (
    "From the paper's method section, experiment setup and (if given) architecture figure, extract:\n"
    "- base_model: the base LLM's configuration (name, n_layers, n_heads, n_kv_heads, head_dim, hidden_size, "
    "max_context). Use only values the paper states or that follow directly from the model it names; "
    "leave base_model null if you cannot determine it.\n"
    "- kv_plugin: where/how the method compresses the KV cache (family, granularity, budget, phase).\n"
    "- reported_kv_memory_gb: KV-cache memory the paper reports for its method (GB), if any.\n"
    "- nodes/edges: the attention block and where the KV cache and the plug-in attach; repeated_block, "
    "num_layers, pos_encoding if stated. Do not invent components."
)
_BUDGET_RE = re.compile(r"(\d+(?:\.\d+)?)[\s-]*(%|bits?|tokens?)", re.I)


def _section(paper: ParsedPaper, *names: str) -> str:
    return "\n\n".join(body for key, body in paper.sections.items() if any(n in key.lower() for n in names))


def run(paper: ParsedPaper, provider: LLMProvider, figure_png: Optional[bytes] = None, *,
        context_len: Optional[int] = None, effort: str = "medium",
        out_dir: Optional[Path] = Path("data/graphs")) -> ArchitectureGraph:
    """Send the figure as an image block plus the method text; returns the graph with kv_memory_check filled."""
    method = _section(paper, "method", "approach", "full_text")
    setup = _section(paper, "experiment", "setup", "implementation")
    user = f"Paper id: {paper.paper_id}\n\nMETHOD:\n{method[:40000]}\n\nEXPERIMENT SETUP:\n{setup[:20000]}"
    extraction, _usage = provider.extract(SYSTEM, user, ArchitectureExtraction, effort=effort,
                                          images=[figure_png] if figure_png else None)
    graph = ArchitectureGraph(paper_id=paper.paper_id, **extraction.model_dump())
    ctx = context_len or (graph.base_model.max_context if graph.base_model else None)
    if graph.base_model and ctx:
        graph.kv_memory_check = kv_memory_check(graph, ctx)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{paper.paper_id.replace(':', '_')}.json").write_text(graph.model_dump_json(indent=2))
    return graph


def kv_bytes(base: BaseModelConfig, context_len: int, bytes_per_elem: float = 2.0, batch: int = 1) -> float:
    """Uncompressed KV cache: 2 (K and V) x layers x kv_heads x head_dim x context x bytes x batch."""
    return 2 * base.n_layers * base.n_kv_heads * base.head_dim * context_len * bytes_per_elem * batch


def fraction_kept(kv: Optional[KVPlugin], context_len: int) -> Optional[float]:
    """Share of the full fp16 cache that remains, parsed from the budget string ('20%', '4-bit', '512 tokens')."""
    if kv is None or not kv.budget:
        return None
    m = _BUDGET_RE.search(kv.budget)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2).lower()
    if unit == "%":
        return val / 100.0
    if unit.startswith("bit"):
        return val / 16.0
    return min(1.0, val / context_len)


def kv_memory_check(graph: ArchitectureGraph, context_len: int, *, batch: int = 1, tol: float = 0.30) -> dict:
    """Compare the KV memory the paper reports with what the config + budget imply.
    status: ok | mismatch | skipped. A mismatch flags an extraction error or an unclear paper; it is not proof."""
    if graph.base_model is None:
        return {"status": "skipped", "reason": "no base model config"}
    full_gb = kv_bytes(graph.base_model, context_len, batch=batch) / 1e9
    frac = fraction_kept(graph.kv_plugin, context_len)
    result = {"context_len": context_len, "full_cache_gb": round(full_gb, 3), "fraction_kept": frac}
    if graph.reported_kv_memory_gb is None or frac is None:
        return {**result, "status": "skipped", "reason": "no reported memory or unparseable budget"}
    expected = full_gb * frac
    rel = abs(expected - graph.reported_kv_memory_gb) / max(graph.reported_kv_memory_gb, 1e-9)
    return {**result, "expected_gb": round(expected, 3), "reported_gb": graph.reported_kv_memory_gb,
            "rel_error": round(rel, 3), "status": "ok" if rel <= tol else "mismatch"}


def count_params(graph: ArchitectureGraph) -> None:
    """Superseded by kv_memory_check() for the KV-cache topic (see docs/ROLES.md)."""
    return None
