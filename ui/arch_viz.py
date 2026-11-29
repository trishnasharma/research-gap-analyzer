"""Architecture visualization logic (owner: Person C).

Pure functions, no Streamlit, so they are easy to test:
- to_dot():              ArchitectureGraph -> Graphviz DOT text (the diagram)
- diff_graphs():         two graphs -> which components / settings differ
- kv_cache_bytes():      KV-cache memory from the base model's numbers
- compressed_kv_bytes(): estimated memory after the method's budget / bit-width
- check_against_config():extracted numbers vs. the model's Hugging Face config
"""
from __future__ import annotations

import re
from typing import Optional

from app.schemas import ArchitectureGraph, ArchNode

# Fill colors per component type (Graphviz color names / hex).
TYPE_COLORS = {
    "embedding": "#E8EEF7",
    "attention": "#D6E4FF",
    "kv_cache": "#FFE7BA",
    "norm": "#EFEFEF",
    "ffn": "#E3F4E1",
    "lm_head": "#E8EEF7",
    "kv_method": "#FFD6D6",
}
DIFF_COLORS = {"changed": "#FFB347", "only_here": "#7BD389"}

# Which params to print inside each box (keeps the diagram readable).
SHOWN_PARAMS = {
    "embedding": ["model", "hidden_size"],
    "attention": ["variant", "num_heads", "num_kv_heads", "head_dim"],
    "kv_cache": ["dtype"],
    "norm": ["variant"],
    "ffn": ["variant"],
    "kv_method": ["name", "family", "granularity", "budget", "phase"],
}


def params(node: ArchNode) -> dict[str, str]:
    return {p.key: p.value for p in node.params}


def node_by_type(graph: ArchitectureGraph, node_type: str) -> Optional[ArchNode]:
    return next((n for n in graph.nodes if n.type == node_type), None)


def _esc(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def _label(node: ArchNode, changed_keys: set[str] = frozenset()) -> str:
    p = params(node)
    title = p.get("name", node.type) if node.type == "kv_method" else node.type.replace("_", " ")
    lines = [title.upper() if node.type == "kv_method" else title]
    for key in SHOWN_PARAMS.get(node.type, []):
        if key in p and key != "name":
            mark = " *" if key in changed_keys else ""
            lines.append(f"{key}: {p[key]}{mark}")
    return "\\n".join(_esc(line) for line in lines)


def to_dot(graph: ArchitectureGraph, diff: Optional[dict[str, dict]] = None) -> str:
    """Render one graph as Graphviz DOT.

    The repeated decoder block is drawn inside a box labeled "x N layers".
    The KV-cache method is drawn outside the block with a dashed arrow into the KV cache.
    `diff` (from diff_graphs, per node type) highlights changed or unique components.
    """
    diff = diff or {}
    repeated = set(graph.repeated_block)
    lines = [
        "digraph G {",
        '  rankdir=TB; bgcolor="transparent"; nodesep=0.4; ranksep=0.35;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
        '  edge [fontname="Helvetica", fontsize=9, color="#8A8F98", fontcolor="#8A8F98"];',
        '  fontname="Helvetica"; fontcolor="#8A8F98";',
    ]

    def node_line(n: ArchNode) -> str:
        info = diff.get(n.type, {})
        status = info.get("status")
        fill = DIFF_COLORS.get(status, TYPE_COLORS.get(n.type, "#FFFFFF"))
        shape = "note" if n.type == "kv_method" else ("cylinder" if n.type == "kv_cache" else "box")
        pen = "2" if status else "1"
        label = _label(n, set(info.get("changed_keys", [])))
        return f'  "{n.id}" [label="{label}", fillcolor="{fill}", shape={shape}, penwidth={pen}];'

    outside = [n for n in graph.nodes if n.id not in repeated]
    inside = [n for n in graph.nodes if n.id in repeated]
    for n in outside:
        lines.append(node_line(n))
    if inside:
        layers = f" x {graph.num_layers} layers" if graph.num_layers else ""
        lines.append("  subgraph cluster_block {")
        lines.append(f'    label="Decoder layer{layers}"; style="rounded,dashed"; color="#8A8F98"; fontcolor="#8A8F98"; fontname="Helvetica"; fontsize=10;')
        for n in inside:
            lines.append("  " + node_line(n))
        lines.append("  }")

    types = {n.id: n.type for n in graph.nodes}
    pairs = {(e.src, e.dst) for e in graph.edges}
    for e in graph.edges:
        src_t, dst_t = types.get(e.src), types.get(e.dst)
        if src_t == "kv_method":
            attrs = '[style=dashed, color="#E0565B", fontcolor="#E0565B", label=" compresses"]'
        elif src_t == "attention" and dst_t == "kv_cache":
            # one two-way arrow instead of separate read and write arrows
            attrs = '[dir=both, label=" read/write K,V"]' if (e.dst, e.src) in pairs else '[label=" write K,V"]'
        elif src_t == "kv_cache" and dst_t == "attention" and (e.dst, e.src) in pairs:
            continue
        else:
            attrs = ""
        lines.append(f'  "{e.src}" -> "{e.dst}" {attrs};')

    if graph.pos_encoding:
        lines.append(f'  labelloc="b"; label="position encoding: {_esc(graph.pos_encoding)}"; fontsize=9;')
    lines.append("}")
    return "\n".join(lines)


def diff_graphs(a: ArchitectureGraph, b: ArchitectureGraph) -> tuple[list[dict], dict, dict]:
    """Compare two graphs component by component (matched by node type).

    Returns (rows for a table, highlight map for a, highlight map for b).
    """
    rows: list[dict] = []
    hl_a: dict[str, dict] = {}
    hl_b: dict[str, dict] = {}
    types = sorted({n.type for n in a.nodes} | {n.type for n in b.nodes})
    for t in types:
        na, nb = node_by_type(a, t), node_by_type(b, t)
        if na and not nb:
            hl_a[t] = {"status": "only_here"}
            rows.append({"component": t, "setting": "(whole component)", "A": "present", "B": "absent"})
            continue
        if nb and not na:
            hl_b[t] = {"status": "only_here"}
            rows.append({"component": t, "setting": "(whole component)", "A": "absent", "B": "present"})
            continue
        pa, pb = params(na), params(nb)
        changed = [k for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)]
        if changed:
            hl_a[t] = {"status": "changed", "changed_keys": changed}
            hl_b[t] = {"status": "changed", "changed_keys": changed}
            for k in changed:
                rows.append({"component": t, "setting": k, "A": pa.get(k, "-"), "B": pb.get(k, "-")})
    if a.num_layers != b.num_layers:
        rows.append({"component": "model", "setting": "num_layers", "A": a.num_layers, "B": b.num_layers})
    if a.pos_encoding != b.pos_encoding:
        rows.append({"component": "model", "setting": "pos_encoding", "A": a.pos_encoding, "B": b.pos_encoding})
    return rows, hl_a, hl_b


def kv_cache_bytes(num_layers: int, num_kv_heads: int, head_dim: int, seq_len: int,
                   bytes_per_value: float = 2.0, batch: int = 1) -> float:
    """Full KV-cache size: 2 (K and V) x layers x KV heads x head_dim x tokens x bytes."""
    return 2 * num_layers * num_kv_heads * head_dim * seq_len * bytes_per_value * batch


def base_kv_bytes(graph: ArchitectureGraph, seq_len: int) -> Optional[float]:
    attn = node_by_type(graph, "attention")
    if not attn or not graph.num_layers:
        return None
    p = params(attn)
    try:
        return kv_cache_bytes(graph.num_layers, int(p["num_kv_heads"]), int(p["head_dim"]), seq_len)
    except (KeyError, ValueError):
        return None


def compressed_kv_bytes(graph: ArchitectureGraph, seq_len: int) -> Optional[float]:
    """Rough estimate after compression, from the method's `budget` text.

    "20%" -> keep 20% of tokens. "2-bit" -> 2/16 of fp16 size. Anything else -> unknown (None).
    """
    full = base_kv_bytes(graph, seq_len)
    method = node_by_type(graph, "kv_method")
    if full is None or not method:
        return None
    budget = params(method).get("budget", "")
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", budget)
    if pct:
        return full * float(pct.group(1)) / 100
    bits = re.search(r"(\d+)\s*-?\s*bit", budget)
    if bits:
        return full * int(bits.group(1)) / 16
    return None


def check_against_config(graph: ArchitectureGraph, config: dict) -> list[dict]:
    """Compare extracted base-model numbers with Hugging Face config.json values."""
    attn = node_by_type(graph, "attention")
    emb = node_by_type(graph, "embedding")
    pa = params(attn) if attn else {}
    pe = params(emb) if emb else {}
    pairs = [
        ("num_hidden_layers", graph.num_layers),
        ("num_attention_heads", pa.get("num_heads")),
        ("num_key_value_heads", pa.get("num_kv_heads")),
        ("hidden_size", pe.get("hidden_size")),
    ]
    rows = []
    for key, extracted in pairs:
        expected = config.get(key)
        ok = extracted is not None and expected is not None and str(extracted) == str(expected)
        rows.append({"setting": key, "extracted": extracted, "hf_config": expected, "match": ok})
    return rows


def human_bytes(n: Optional[float]) -> str:
    if n is None:
        return "unknown"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"
