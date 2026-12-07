"""Interactive 3D model view (owner: Person C). Plotly Mesh3d, so it can be rotated and zoomed.

What is drawn, to one scale shared by every model on screen:
- the decoder stack: one slab per layer (attention block + MLP block), width ~ hidden / intermediate size
- each layer's KV cache: a block behind the attention block, x ~ KV heads x head dim (so GQA models look
  thinner), y ~ context length (tokens), one block per layer
- the KV method's effect, by family:
    eviction (% or token budget)   -> only the kept tokens stay solid, the rest is a ghost
    sliding window + sink          -> a few sink tokens at the start + a recent window at the end
    layer-wise budget (PyramidKV)  -> the kept length shrinks from bottom to top layers (a pyramid)
    quantization (n-bit)           -> the block gets thinner (n/16 of fp16), recent tokens full height
    merging across layers          -> upper-middle layers share the cache of the layer below (ghost)
  Anything the paper doesn't give as a number (e.g. "fixed token budget") uses the assumed budget
  from the controls, and the figure says so.

`kv_layout` (which part of each layer's cache is kept) is plain data and tested; `figure` draws it.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import plotly.graph_objects as go

from app.schemas import ArchitectureGraph
from ui import arch_viz

COLORS = {"attention": "#4C78A8", "mlp": "#59A14F", "embed": "#9C755F", "kept": "#E45756",
          "quant": "#F28E2B", "full": "#E45756", "ghost": "#BAB0AC", "shared": "#BAB0AC"}
LAYER_H, LAYER_GAP = 0.16, 0.09
X_SCALE_MAX = 4.0              # widest hidden size on screen -> 4 units
Y_PER_TOKEN = 16.0 / 131072    # 128K tokens -> 16 units deep (32K -> 4)
MIN_SEG = 0.06                 # keep tiny kept parts (4 sink tokens) visible


@dataclass
class ModelSpec:
    label: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: Optional[int] = None
    vocab: Optional[int] = None
    method: dict = field(default_factory=dict)     # name, family, granularity, budget, rule


NEEDED = {"layers": "layers", "heads": "attention heads", "kv_heads": "KV heads", "head_dim": "head size"}


def _dims(g: ArchitectureGraph, config: Optional[dict] = None) -> tuple[dict, str]:
    """(model dimensions, model name) from the graph's base_model, else its nodes + the HF config."""
    if g.base_model:
        b = g.base_model
        d = {"layers": b.n_layers, "hidden": b.hidden_size or b.n_heads * b.head_dim, "heads": b.n_heads,
             "kv_heads": b.n_kv_heads, "head_dim": b.head_dim, "intermediate": None, "vocab": None}
        return d, b.name
    e = arch_viz.node_by_type(g, "embedding")
    return arch_viz.tensor_dims(g, config), (arch_viz.params(e).get("model", "") if e else "")


def missing_dims(g: ArchitectureGraph, config: Optional[dict] = None) -> list[str]:
    """Which of the numbers the 3D view needs are missing, in words ([] = it can be drawn)."""
    d, _ = _dims(g, config)
    out = [label for k, label in NEEDED.items() if not d.get(k)]
    if not out and not d.get("hidden"):
        out.append("hidden size")
    return out


def spec_from_graph(g: ArchitectureGraph, config: Optional[dict] = None) -> Optional[ModelSpec]:
    """From the sample graphs (node params + HF config) or from B's architecture pass (base_model + kv_plugin)."""
    method: dict = {}
    m = arch_viz.node_by_type(g, "kv_method")
    if m:
        method = arch_viz.params(m)
    elif g.kv_plugin:
        method = {k: v for k, v in g.kv_plugin.model_dump().items() if v}
    d, model = _dims(g, config)
    if missing_dims(g, config):
        return None
    name = method.get("name") or g.paper_id
    return ModelSpec(label=f"{name} ({model})", layers=d["layers"], hidden=d["hidden"], heads=d["heads"],
                     kv_heads=d["kv_heads"], head_dim=d["head_dim"], intermediate=d.get("intermediate"),
                     vocab=d.get("vocab"), method=method)


# ---------- which part of each layer's KV cache is kept ----------

@dataclass
class Segment:
    start: int          # first token
    end: int            # last token (exclusive)
    height: float       # share of the full fp16 block height (1 = fp16, 0.125 = 2-bit)
    state: str          # kept | ghost | quant | full | shared


def _budget(method: dict, seq_len: int, assumed: int) -> tuple[Optional[float], Optional[int], bool]:
    """(fraction of tokens kept, bits, assumed?) from the budget text."""
    text = str(method.get("budget", ""))
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if pct:
        return float(pct.group(1)) / 100, None, False
    bits = re.search(r"(\d+)\s*-?\s*bits?", text)
    if bits:
        return None, int(bits.group(1)), False
    toks = re.search(r"(\d+)\s*tokens?", text)
    if toks:
        return min(1.0, int(toks.group(1)) / seq_len), None, False
    return min(1.0, assumed / seq_len), None, True


def kv_layout(spec: ModelSpec, seq_len: int, assumed_budget: int = 2048) -> tuple[list[list[Segment]], str]:
    """Per layer, the cache segments to draw; plus a one-line note on what was assumed."""
    m = spec.method
    family = str(m.get("family", "")).lower()
    gran = str(m.get("granularity", "")).lower() + " " + str(m.get("rule", "")).lower()
    frac, bits, assumed = _budget(m, seq_len, assumed_budget)
    L = spec.layers
    note = ""
    full = [Segment(0, seq_len, 1.0, "full")]

    if not m:
        return [full[:] for _ in range(L)], "No KV method: full fp16 cache."
    if "quant" in family or bits:
        b = bits or 4
        recent = min(seq_len, 128)
        note = f"{b}-bit cache ({b}/16 of fp16 height); last {recent} tokens kept in fp16." + (
            "" if bits else " Bit-width not stated: 4-bit assumed.")
        layer = [Segment(0, seq_len - recent, b / 16, "quant"), Segment(seq_len - recent, seq_len, 1.0, "full")]
        return [layer[:] for _ in range(L)], note
    if "merg" in family:
        start = L // 2
        layers = []
        for i in range(L):
            shared = i >= start and (i - start) % 2 == 1
            layers.append([Segment(0, seq_len, 1.0, "shared" if shared else "kept")])
        return layers, f"Layers {start}–{L - 1} merged in pairs: every second one reuses the cache below (ghost)."
    if "sink" in family or "window" in family:
        window = max(1, int((frac or assumed_budget / seq_len) * seq_len) - 4)
        note = f"4 sink tokens + recent window of {window:,} tokens" + (" (window assumed)." if assumed else ".")
        layer = [Segment(0, 4, 1.0, "kept"), Segment(4, max(4, seq_len - window), 1.0, "ghost"),
                 Segment(max(4, seq_len - window), seq_len, 1.0, "kept")]
        return [layer[:] for _ in range(L)], note
    if "layer" in gran or "pyramid" in gran:
        avg = frac * seq_len
        layers = []
        for i in range(L):
            share = 1.8 - 1.6 * i / max(1, L - 1)            # 1.8x avg at the bottom, 0.2x at the top
            keep = int(min(seq_len, avg * share))
            layers.append([Segment(0, keep, 1.0, "kept"), Segment(keep, seq_len, 1.0, "ghost")])
        return layers, (f"Layer-wise budget: lower layers keep more (avg {int(avg):,} tokens/layer"
                        + (", assumed)." if assumed else ")."))
    # token eviction (default)
    keep = max(1, int(frac * seq_len))
    note = f"Keeps {keep:,} of {seq_len:,} tokens per layer ({keep / seq_len:.0%})" + (" (budget assumed)." if assumed else ".")
    layer = [Segment(0, keep, 1.0, "kept"), Segment(keep, seq_len, 1.0, "ghost")]
    return [layer[:] for _ in range(L)], note


def kv_bytes_kept(spec: ModelSpec, layout: list[list[Segment]]) -> float:
    per_token_layer = 2 * spec.kv_heads * spec.head_dim * 2           # K and V, fp16 bytes
    return sum((s.end - s.start) * s.height * per_token_layer
               for layer in layout for s in layer if s.state in ("kept", "quant", "full"))


# ---------- drawing ----------

class _Boxes:
    """Many boxes merged into one Mesh3d trace per style (fast to render)."""

    def __init__(self):
        self.groups: dict[tuple, dict] = {}
        self.edges: list[Optional[tuple]] = []

    def add(self, x0, x1, y0, y1, z0, z1, color, opacity, hover, edges=True):
        g = self.groups.setdefault((color, opacity), {"x": [], "y": [], "z": [], "i": [], "j": [], "k": [], "t": []})
        n = len(g["x"])
        for x, y, z in [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]:
            g["x"].append(x); g["y"].append(y); g["z"].append(z); g["t"].append(hover)
        for a, b, c in [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                        (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]:
            g["i"].append(n + a); g["j"].append(n + b); g["k"].append(n + c)
        if edges:
            p = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z0),
                 (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (x0, y0, z1)]
            self.edges += p + [None] + [(x1, y0, z0), (x1, y0, z1), None, (x1, y1, z0), (x1, y1, z1), None,
                                        (x0, y1, z0), (x0, y1, z1), None]

    def traces(self) -> list:
        out = []
        for (color, opacity), g in self.groups.items():
            out.append(go.Mesh3d(x=g["x"], y=g["y"], z=g["z"], i=g["i"], j=g["j"], k=g["k"], color=color,
                                 opacity=opacity, flatshading=True, hovertext=g["t"], hoverinfo="text",
                                 lighting=dict(ambient=0.55, diffuse=0.8, specular=0.2, roughness=0.6),
                                 lightposition=dict(x=200, y=-300, z=400), showscale=False))
        if self.edges:
            xs = [p[0] if p else None for p in self.edges]
            ys = [p[1] if p else None for p in self.edges]
            zs = [p[2] if p else None for p in self.edges]
            out.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", hoverinfo="skip", showlegend=False,
                                    line=dict(color="rgba(20,20,30,0.55)", width=1.5)))
        return out


def _gb(b: float) -> str:
    return f"{b / 1e9:.2f} GB" if b >= 1e8 else f"{b / 1e6:.0f} MB"


def figure(specs: list[ModelSpec], seq_len: int = 32768, assumed_budget: int = 2048,
           height: int = 640) -> tuple[go.Figure, list[dict]]:
    """The 3D figure for one or more models side by side, plus a summary row per model."""
    boxes, labels, summary = _Boxes(), [], []
    max_hidden = max(s.hidden for s in specs)
    X = X_SCALE_MAX / max_hidden
    x_off = 0.0
    for s in specs:
        layout, note = kv_layout(s, seq_len, assumed_budget)
        attn_w = s.hidden * X
        mlp_w = (s.intermediate or 4 * s.hidden) * X * 0.5           # half scale so the stack stays compact
        kv_w = s.kv_heads * s.head_dim * X
        depth = 1.0
        kv_y0 = depth + 0.5
        top = s.layers * (LAYER_H + LAYER_GAP)
        # embedding and LM head
        emb = f"<b>Embedding</b><br>vocab {s.vocab:,} × hidden {s.hidden:,}" if s.vocab else f"<b>Embedding</b><br>hidden {s.hidden:,}"
        boxes.add(x_off, x_off + attn_w + 0.25 + mlp_w, 0, depth, -0.45, -0.2, COLORS["embed"], 1.0, emb)
        boxes.add(x_off, x_off + attn_w + 0.25 + mlp_w, 0, depth, top + 0.05, top + 0.3, COLORS["embed"], 1.0,
                  emb.replace("Embedding", "LM head"))
        for i, layer in enumerate(layout):
            z0 = i * (LAYER_H + LAYER_GAP)
            z1 = z0 + LAYER_H
            boxes.add(x_off, x_off + attn_w, 0, depth, z0, z1, COLORS["attention"], 1.0,
                      f"<b>Layer {i} · attention</b><br>{s.heads} query heads, {s.kv_heads} KV heads, head dim {s.head_dim}",
                      edges=False)
            boxes.add(x_off + attn_w + 0.25, x_off + attn_w + 0.25 + mlp_w, 0, depth, z0, z1, COLORS["mlp"], 1.0,
                      f"<b>Layer {i} · MLP</b><br>hidden {s.hidden:,} → {s.intermediate or 4 * s.hidden:,}",
                      edges=False)
            for seg in layer:
                y0 = kv_y0 + seg.start * Y_PER_TOKEN
                y1 = max(y0 + MIN_SEG, kv_y0 + seg.end * Y_PER_TOKEN)
                ghost = seg.state in ("ghost", "shared")
                hover = (f"<b>Layer {i} · KV cache</b><br>tokens {seg.start:,}–{seg.end:,}<br>"
                         + {"kept": "kept", "full": "kept (fp16)", "quant": f"quantized ({seg.height * 16:.0f}-bit)",
                            "ghost": "dropped by the method", "shared": "merged: reuses the layer below"}[seg.state])
                boxes.add(x_off, x_off + kv_w, y0, y1, z0, z0 + LAYER_H * seg.height,
                          COLORS[seg.state], 0.10 if ghost else 0.95, hover, edges=False)
        full = 2 * s.layers * s.kv_heads * s.head_dim * seq_len * 2
        kept = kv_bytes_kept(s, layout)
        cx = x_off + (attn_w + mlp_w) / 2
        labels += [
            (cx, depth / 2, top + 0.9, f"<b>{s.label}</b>"),
            (x_off + attn_w / 2, -0.9, -1.0, "attention"),
            (x_off + attn_w + 0.25 + mlp_w / 2, -0.9, -1.0, "MLP"),
            (x_off - 0.6, kv_y0 + seq_len * Y_PER_TOKEN / 2, top + 0.35, f"KV cache · {seq_len:,} tokens →"),
            (x_off - 0.9, -0.2, top / 2, f"{s.layers} layers"),
        ]
        summary.append({"model": s.label, "layers": s.layers, "KV heads × head dim": f"{s.kv_heads} × {s.head_dim}",
                        "full KV cache": _gb(full), "after method (est.)": _gb(kept),
                        "kept": f"{kept / full:.0%}", "how": note})
        x_off += max(attn_w + 0.25 + mlp_w, kv_w) + 3.0
    fig = go.Figure(boxes.traces())
    fig.add_trace(go.Scatter3d(x=[l[0] for l in labels], y=[l[1] for l in labels], z=[l[2] for l in labels],
                               text=[l[3] for l in labels], mode="text", hoverinfo="skip", showlegend=False,
                               textfont=dict(size=13)))
    # aspectmode "data": one unit is the same length on every axis. The camera steps back for each
    # extra model so side-by-side scenes still fit.
    zoom = 1.0 + 0.6 * (len(specs) - 1)
    # one model: from the front-left, so the KV cache's token axis shows; several: from the front and above,
    # so the models stand side by side and the KV caches behind them stay visible
    ex, ey, ez = (-0.78, -0.5, 0.3) if len(specs) == 1 else (-0.4, -0.75, 0.8)
    axis = dict(visible=False, showbackground=False)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data",
                                 camera=dict(eye=dict(x=ex * zoom, y=ey * zoom, z=ez * zoom),
                                             center=dict(x=0, y=0, z=-0.08), up=dict(x=0, y=0, z=1))))
    return fig, summary
