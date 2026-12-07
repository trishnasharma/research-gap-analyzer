"""Architecture visualization logic (owner: Person C).

Pure functions, no Streamlit, so they are easy to test:
- to_dot():              ArchitectureGraph -> Graphviz DOT text (the diagram)
- diff_graphs():         two graphs -> which components / settings differ
- kv_cache_bytes():      KV-cache memory from the base model's numbers
- compressed_kv_bytes(): estimated memory after the method's budget / bit-width
- check_against_config():extracted numbers vs. the model's Hugging Face config
- tensor_boxes() / to_3d_svg(): "Tensor sizes" view, an oblique-projection SVG of the main tensors
"""
from __future__ import annotations

import math
import re
from typing import Optional
from xml.sax.saxutils import escape as _xml_esc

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
    """Full fp16 KV cache: from the base_model config (real runs), else the attention node (sample graphs)."""
    b = graph.base_model
    if b and b.n_layers and b.n_kv_heads and b.head_dim:
        return kv_cache_bytes(b.n_layers, b.n_kv_heads, b.head_dim, seq_len)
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
    budget = params(method).get("budget", "") if method else ((graph.kv_plugin.budget or "") if graph.kv_plugin else "")
    if full is None or not budget:
        return None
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


# ---------- 3D "Tensor sizes" view ----------

def _int(value) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _node_params(graph: ArchitectureGraph, node_type: str) -> dict[str, str]:
    node = node_by_type(graph, node_type)
    return params(node) if node else {}


def tensor_dims(graph: ArchitectureGraph, config: Optional[dict] = None) -> dict[str, Optional[int]]:
    """Model dimensions for the 3D view. The Hugging Face config wins; the graph fills the gaps."""
    config = config or {}
    pa = _node_params(graph, "attention")
    pe = _node_params(graph, "embedding")
    pf = _node_params(graph, "ffn")
    dims = {
        "hidden": _int(config.get("hidden_size")) or _int(pe.get("hidden_size")),
        "vocab": _int(config.get("vocab_size")) or _int(pe.get("vocab_size")),
        "intermediate": _int(config.get("intermediate_size")) or _int(pf.get("intermediate_size")),
        "layers": _int(config.get("num_hidden_layers")) or graph.num_layers,
        "heads": _int(config.get("num_attention_heads")) or _int(pa.get("num_heads")),
        "kv_heads": _int(config.get("num_key_value_heads")) or _int(pa.get("num_kv_heads")),
        "head_dim": _int(config.get("head_dim")) or _int(pa.get("head_dim")),
    }
    if not dims["head_dim"] and dims["hidden"] and dims["heads"]:
        dims["head_dim"] = dims["hidden"] // dims["heads"]
    if not dims["kv_heads"] and dims["heads"]:
        dims["kv_heads"] = dims["heads"]          # no GQA info -> assume MHA
    return dims


def _fmt(n: int) -> str:
    return f"{n:,}"


def tensor_boxes(graph: ArchitectureGraph, config: Optional[dict] = None,
                 seq_len: int = 4096, bytes_per_value: float = 2.0) -> tuple[list[dict], list[str]]:
    """The boxes the 3D view draws, as plain data (easy to test).

    Each box: name, kind (node type, for color), dims (x, y, z) in elements, shape label (one line),
    shape_lines (the same label wrapped for drawing), bytes, note.
    Returns (boxes, names of boxes skipped because a dimension is unknown).
    """
    d = tensor_dims(graph, config)
    ffn_mats = 3 if "glu" in _node_params(graph, "ffn").get("variant", "").lower() else 2
    kv_dim = d["kv_heads"] * d["head_dim"] if d["kv_heads"] and d["head_dim"] else None
    # name, kind, required dims, (x, y, z), shape label, element count, note
    specs = [
        ("Embedding", "embedding", ["vocab", "hidden"],
         lambda: (d["hidden"], d["vocab"], 1),
         lambda: f"vocab {_fmt(d['vocab'])} x hidden {_fmt(d['hidden'])}",
         lambda: d["vocab"] * d["hidden"], ""),
        ("W_Q", "attention", ["hidden", "heads", "head_dim"],
         lambda: (d["head_dim"], d["hidden"], d["heads"]),
         lambda: f"hidden {_fmt(d['hidden'])} -> {d['heads']} heads x {d['head_dim']}",
         lambda: d["hidden"] * d["heads"] * d["head_dim"], "per layer"),
        ("W_K", "attention", ["hidden", "kv_heads", "head_dim"],
         lambda: (d["head_dim"], d["hidden"], d["kv_heads"]),
         lambda: f"hidden {_fmt(d['hidden'])} -> {d['kv_heads']} KV heads x {d['head_dim']}",
         lambda: d["hidden"] * d["kv_heads"] * d["head_dim"], "per layer"),
        ("W_V", "attention", ["hidden", "kv_heads", "head_dim"],
         lambda: (d["head_dim"], d["hidden"], d["kv_heads"]),
         lambda: f"hidden {_fmt(d['hidden'])} -> {d['kv_heads']} KV heads x {d['head_dim']}",
         lambda: d["hidden"] * d["kv_heads"] * d["head_dim"], "per layer"),
        ("KV cache", "kv_cache", ["layers", "kv_heads", "head_dim"],
         lambda: (seq_len, d["layers"], kv_dim),
         lambda: f"2 x {d['layers']} layers x {d['kv_heads']} KV heads | x {d['head_dim']} dims x {_fmt(seq_len)} tokens",
         lambda: 2 * d["layers"] * kv_dim * seq_len, "K and V, all layers"),
        ("FFN", "ffn", ["hidden", "intermediate"],
         lambda: (d["intermediate"], d["hidden"], ffn_mats),
         lambda: f"hidden {_fmt(d['hidden'])} -> intermediate {_fmt(d['intermediate'])} | ({ffn_mats} matrices)",
         lambda: ffn_mats * d["hidden"] * d["intermediate"], "per layer"),
        ("LM head", "lm_head", ["hidden", "vocab"],
         lambda: (d["vocab"], d["hidden"], 1),
         lambda: f"hidden {_fmt(d['hidden'])} x vocab {_fmt(d['vocab'])}",
         lambda: d["hidden"] * d["vocab"], ""),
    ]
    boxes, skipped = [], []
    for name, kind, required, xyz, shape, count, note in specs:
        if any(not d.get(k) for k in required):
            skipped.append(name)
            continue
        lines = shape().split(" | ")
        boxes.append({"name": name, "kind": kind, "dims": xyz(), "shape": " ".join(lines), "shape_lines": lines,
                      "bytes": count() * bytes_per_value, "note": note})
    return boxes, skipped


def _shade(hex_color: str, factor: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02X}{:02X}{:02X}".format(*(max(0, min(255, int(c * factor))) for c in (r, g, b)))


def _scaler(values: list[int], mode: str, max_px: float, min_px: float):
    """Map element counts to pixels: log2 or sqrt, normalized so the largest dim gets max_px."""
    f = (lambda n: math.log2(n + 1)) if mode == "log" else math.sqrt
    top = max(f(v) for v in values) or 1.0
    return lambda n: max(min_px, f(n) / top * max_px)


_FONT = 'font-family="Helvetica, Arial, sans-serif"'


def to_3d_svg(graph: ArchitectureGraph, config: Optional[dict] = None, seq_len: int = 4096,
              scale: str = "log", max_px: float = 170.0) -> str:
    """Oblique-projection SVG with one box per tensor; width / height / depth scale with its dims.

    `scale` is "log" (default; every box stays visible) or "sqrt" (closer to true proportions).
    The KV cache box is outlined in red. If the method has a % or bit-width budget,
    the kept part is drawn as a filled slice of the front face and labeled with compressed_kv_bytes().
    Pure string output, no extra dependencies.
    """
    if scale not in ("log", "sqrt"):
        raise ValueError("scale must be 'log' or 'sqrt'")
    boxes, skipped = tensor_boxes(graph, config, seq_len)
    text_color, accent = "#8A8F98", "#E0565B"
    if not boxes:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="420" height="40">'
                f'<text x="8" y="24" {_FONT} font-size="12" fill="{text_color}">'
                f'Not enough dimensions to draw tensor sizes.</text></svg>')

    size = _scaler([v for b in boxes for v in b["dims"]], scale, max_px, 3.0)
    depth = 0.5 * math.cos(math.radians(45))      # cabinet projection: depth at half length, 45 degrees
    full = base_kv_bytes(graph, seq_len)
    comp = compressed_kv_bytes(graph, seq_len)
    ratio = comp / full if (comp is not None and full) else None

    geo = []
    for b in boxes:
        x, y, z = b["dims"]
        geo.append((size(x), size(y), size(z) * depth if z > 1 else 4.0))
    gap = 26
    label_h = 50 + 14 * max(len(b["shape_lines"]) for b in boxes)
    base_y = 28 + max(dz for _, _, dz in geo) + max(h for _, h, _ in geo)
    char_px = 5.6                                  # rough width of one 10px Helvetica character
    col_w = [max(w + dz, 120, char_px * max(len(t) for t in b["shape_lines"]) + 10)
             for b, (w, _, dz) in zip(boxes, geo)]
    width = int(sum(col_w) + gap * (len(boxes) + 1))
    height = int(base_y + label_h + (18 if skipped else 0) + 8)

    def poly(points, fill, stroke, sw=1.0, extra=""):
        pts = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'

    def text(tx, ty, s, size_=11, weight="normal", fill=text_color, anchor="middle"):
        return (f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" {_FONT} '
                f'font-size="{size_}" font-weight="{weight}" fill="{fill}">{_xml_esc(s)}</text>')

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;height:auto" role="img" '
           f'aria-label="Tensor sizes for {_xml_esc(graph.paper_id)}">']
    cursor = gap
    for b, (w, h, dz), cw in zip(boxes, geo, col_w):
        x0, y0 = cursor + (cw - (w + dz)) / 2, base_y
        color = TYPE_COLORS.get(b["kind"], "#FFFFFF")
        is_kv = b["kind"] == "kv_cache"
        stroke, sw = (accent, 2.5) if is_kv else ("#6B7079", 1.0)
        front = [(x0, y0), (x0 + w, y0), (x0 + w, y0 - h), (x0, y0 - h)]
        top = [(x0, y0 - h), (x0 + w, y0 - h), (x0 + w + dz, y0 - h - dz), (x0 + dz, y0 - h - dz)]
        side = [(x0 + w, y0), (x0 + w + dz, y0 - dz), (x0 + w + dz, y0 - h - dz), (x0 + w, y0 - h)]
        out.append(f'<g class="box" data-name="{_xml_esc(b["name"])}">')
        out.append(poly(side, _shade(color, 0.78), stroke, sw))
        out.append(poly(top, _shade(color, 0.9), stroke, sw))
        out.append(poly(front, color, stroke, sw))
        if is_kv and ratio is not None:
            kw = max(2.0, w * ratio)               # kept slice: linear fraction of the drawn width
            kept = [(x0, y0), (x0 + kw, y0), (x0 + kw, y0 - h), (x0, y0 - h)]
            out.append(poly(kept, accent, accent, 1.0, ' fill-opacity="0.45" class="kv-kept"'))
        out.append("</g>")
        cx, ly = x0 + (w + dz) / 2, base_y + 16
        out.append(text(cx, ly, b["name"], 12, "bold", accent if is_kv else text_color))
        for i, line in enumerate(b["shape_lines"]):
            out.append(text(cx, ly + 14 * (i + 1), line, 10))
        ly += 14 * (len(b["shape_lines"]) - 1)
        out.append(text(cx, ly + 28, human_bytes(b["bytes"]) + (f" ({b['note']})" if b["note"] else ""), 10))
        if is_kv and comp is not None:
            out.append(text(cx, ly + 42, f"compressed (est.): {human_bytes(comp)}", 10, "bold", accent))
        cursor += cw + gap
    out.append(text(gap, 16, f"{scale} scale · fp16 bytes · batch 1", 10, anchor="start"))
    if skipped:
        out.append(text(width / 2, height - 8, f"Not drawn (missing dims): {', '.join(skipped)}", 10))
    out.append("</svg>")
    return "\n".join(out)
