"""Pass 2: method section + experiment setup + architecture figure -> ArchitectureGraph.

Output = base model config + (KV-profile topics) the KV plug-in (family, granularity, budget, phase) and
kv_memory_check(); other topics get where the method attaches to the base model in nodes/edges.
Owner: Person B. See docs/WORKFLOW.md.
"""
import re
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

from app.extract import hf_config
from app.providers.base import LLMProvider
from app.schemas import (ArchEdge, ArchitectureGraph, ArchNode, ArchParam, BaseModelConfig,
                         KVPlugin, ParsedPaper)
from app.topics import TOPICS, Topic

_BASE_MODEL = (
    "From the paper's method section, experiment setup and (if given) architecture figure, extract:\n"
    "- base_model: the main base LLM the method is applied to (the one in the main results; if several, the "
    "first one the experiments report). Give its full name with the size as the paper writes it (e.g. "
    "\"LLaMA-7B\", \"OPT-6.7B\", \"Mistral-7B-Instruct-v0.2\"; never just a family like \"OPT\"), and hf_repo if the "
    "paper gives a Hugging Face id or link. Fill a number (n_layers, n_heads, n_kv_heads, head_dim, hidden_size, "
    "max_context) ONLY if the paper itself states it; leave the others null. They are filled in afterwards "
    "from the model's Hugging Face config, and we record which numbers came from the paper.\n"
)
_KV_PARTS = (
    "- kv_plugin: where/how the method compresses the KV cache (family, granularity, budget, phase).\n"
    "- reported_kv_memory_gb: KV-cache memory the paper reports for its method (GB), if any.\n"
    "- nodes/edges: the attention block and where the KV cache and the plug-in attach; repeated_block, "
    "num_layers, pos_encoding if stated. Do not invent components."
)
_GENERIC_PARTS = (
    "- nodes/edges: the base model's blocks and where the paper's method attaches to them (for example extra "
    "draft heads on the last hidden state, a separate draft model, a verification step, an added module); "
    "repeated_block, num_layers, pos_encoding if stated. Do not invent components.\n"
    "- kv_plugin and reported_kv_memory_gb: leave them null."
)


def system_prompt(topic: Optional[Topic] = None) -> str:
    """Base model + HF lookup for every topic; the KV plug-in parts only for topics with a KV profile
    (the KV-cache topic gets the original prompt word for word)."""
    topic = topic or TOPICS["kv-cache"]
    return _BASE_MODEL + (_KV_PARTS if topic.kv_profile else _GENERIC_PARTS)


SYSTEM = system_prompt()   # the KV-cache prompt (kept for callers that import it)

NUMBERS = ("n_layers", "n_heads", "n_kv_heads", "head_dim", "hidden_size", "max_context")


class BaseModelMention(BaseModel):
    """What the model reports about the base LLM: its name, and only the numbers the paper states."""
    name: str
    hf_repo: Optional[str] = Field(default=None, description="Hugging Face id, only if the paper gives it")
    n_layers: Optional[int] = None
    n_heads: Optional[int] = None
    n_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    hidden_size: Optional[int] = None
    max_context: Optional[int] = None


class ArchitectureAnswer(BaseModel):
    """The architecture pass's LLM output. Same as ArchitectureExtraction except base_model, whose
    numbers may be missing here; complete_base_model() fills them before the graph is built."""
    nodes: list[ArchNode] = []
    edges: list[ArchEdge] = []
    base_model: Optional[BaseModelMention] = None
    kv_plugin: Optional[KVPlugin] = None
    reported_kv_memory_gb: Optional[float] = None
    repeated_block: list[str] = Field(default=[], description="node ids repeated N times")
    num_layers: Optional[int] = None
    pos_encoding: Optional[str] = None
    reported_param_count: Optional[int] = None


Lookup = Callable[[str, Optional[str]], Optional[tuple[str, dict]]]


def complete_base_model(mention: Optional[BaseModelMention], lookup: Lookup) -> tuple[Optional[BaseModelConfig], dict]:
    """Paper-stated numbers first, the rest from the HF config. Returns (config or None, provenance) where
    provenance = {"model", "stated_in_paper": [...], "from_config": [...], "config_source", "missing": [...]}."""
    if mention is None:
        return None, {}
    stated = {f: getattr(mention, f) for f in NUMBERS if getattr(mention, f)}
    found = lookup(mention.name, mention.hf_repo)
    source, ref = found if found else (None, {})
    fields = {f: stated.get(f) or ref.get(f) for f in NUMBERS}
    if fields["hidden_size"] and fields["n_heads"] and not fields["head_dim"]:
        fields["head_dim"] = fields["hidden_size"] // fields["n_heads"]
    if fields["n_heads"] and not fields["n_kv_heads"] and source:
        fields["n_kv_heads"] = fields["n_heads"]
    prov = {"model": mention.name, "stated_in_paper": sorted(stated),
            "from_config": sorted(f for f in NUMBERS if f not in stated and fields.get(f)),
            "config_source": source or "none",
            "missing": sorted(f for f in ("n_layers", "n_heads", "n_kv_heads", "head_dim") if not fields[f])}
    if prov["missing"]:
        return None, prov
    return BaseModelConfig(name=mention.name, **fields), prov


def _provenance_node(prov: dict) -> ArchNode:
    """Kept in the graph as an embedding node (the dashboard reads the model name from it)."""
    vals = {"model": prov["model"], "config_source": prov["config_source"],
            "stated_in_paper": ",".join(prov["stated_in_paper"]) or "-",
            "from_config": ",".join(prov["from_config"]) or "-"}
    if prov.get("missing"):
        vals["missing"] = ",".join(prov["missing"])
    return ArchNode(id="base_model", type="embedding", params=[ArchParam(key=k, value=v) for k, v in vals.items()])


_BUDGET_RE = re.compile(r"(\d+(?:\.\d+)?)[\s-]*(%|bits?|tokens?)", re.I)


def _section(paper: ParsedPaper, *names: str) -> str:
    return "\n\n".join(body for key, body in paper.sections.items() if any(n in key.lower() for n in names))


def run(paper: ParsedPaper, provider: LLMProvider, figure_png: Optional[bytes] = None, *,
        context_len: Optional[int] = None, effort: str = "medium",
        out_dir: Optional[Path] = Path("data/graphs"), lookup: Optional[Lookup] = None,
        topic: Optional[Topic] = None) -> ArchitectureGraph:
    """Send the figure as an image block plus the method text; returns the graph with the base model's
    numbers completed from its HF config (lookup; default: repo reference + cache, no network) and
    kv_memory_check filled (KV-profile topics only; default topic: KV cache)."""
    topic = topic or TOPICS["kv-cache"]
    method = _section(paper, "method", "approach", "full_text")
    setup = _section(paper, "experiment", "setup", "implementation")
    user = f"Paper id: {paper.paper_id}\n\nMETHOD:\n{method[:40000]}\n\nEXPERIMENT SETUP:\n{setup[:20000]}"
    answer, _usage = provider.extract(system_prompt(topic), user, ArchitectureAnswer, effort=effort,
                                      images=[figure_png] if figure_png else None)
    if not topic.kv_profile:                   # told to leave them null; never keep KV numbers for other topics
        answer = answer.model_copy(update={"kv_plugin": None, "reported_kv_memory_gb": None})
    lookup = lookup or (lambda name, repo: hf_config.lookup(name, repo))
    base, prov = complete_base_model(answer.base_model, lookup)
    data = answer.model_dump(exclude={"base_model"})
    if prov:
        data["nodes"] = [n for n in data["nodes"] if n["type"] != "embedding" or n["id"] == "base_model"] \
            + [_provenance_node(prov).model_dump()]
    graph = ArchitectureGraph(paper_id=paper.paper_id, base_model=base, **data)
    ctx = context_len or (graph.base_model.max_context if graph.base_model else None)
    if graph.base_model and ctx and topic.kv_profile:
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
