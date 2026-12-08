"""Architecture tab: diagrams, side-by-side diff, KV memory, and a config check (owner: Person C)."""
import pandas as pd
import plotly.express as px
import streamlit as st

from app import fixtures
from app.extract import hf_config
from app.schemas import ArchitectureGraph, BaseModelConfig
from ui import arch_3d, arch_viz


def _method_name(g: ArchitectureGraph, techniques: dict[str, str] | None = None) -> str:
    """The technique's name: the graph's kv_method node, else the paper's main method from the text pass,
    else the paper id."""
    m = arch_viz.node_by_type(g, "kv_method")
    if m and arch_viz.params(m).get("name"):
        return arch_viz.params(m)["name"]
    technique = (techniques or {}).get(g.paper_id)
    return short_name(technique) if technique else g.paper_id


def short_name(name: str, limit: int = 40) -> str:
    """Dropdown-sized technique name: drop text after a colon and long bracketed explanations."""
    name = name.split(":")[0].strip()
    if "(" in name and len(name) > limit:
        name = name.split("(")[0].strip() or name
    return name if len(name) <= limit else name[: limit - 1].rstrip() + "…"


def dropdown_labels(graphs: list[ArchitectureGraph], techniques: dict[str, str] | None = None) -> dict[str, ArchitectureGraph]:
    """'Technique · base model' for each graph; the arXiv id is added only where two labels would clash."""
    base = [f"{_method_name(g, techniques)} · {_model_name(g)}" for g in graphs]
    return {(f"{b} ({g.paper_id.removeprefix('arxiv:')})" if base.count(b) > 1 else b): g
            for b, g in zip(base, graphs)}


def _model_name(g: ArchitectureGraph) -> str:
    if g.base_model:
        return g.base_model.name
    e = arch_viz.node_by_type(g, "embedding")
    return arch_viz.params(e).get("model", "?") if e else "?"


NO_MODEL = {"", "?", "-", "none", "unknown", "unspecified", "n/a"}


def with_config(g: ArchitectureGraph) -> ArchitectureGraph:
    """Fill in a missing base_model from the stored Hugging Face configs (no network), so graphs extracted
    before a name-matching fix (e.g. 'Llama 1-7B' = LLaMA-7B) still get their numbers."""
    if g.base_model:
        return g
    name = _model_name(g)
    found = hf_config.lookup(name) if name.strip().lower() not in NO_MODEL else None
    if not found:
        return g
    fields = found[1]
    if not all(fields.get(k) for k in ("n_layers", "n_heads", "n_kv_heads", "head_dim")):
        return g
    return g.model_copy(update={"base_model": BaseModelConfig(name=name, **fields)})


def why_not_3d(g: ArchitectureGraph, techniques: dict[str, str] | None = None) -> str | None:
    """Why this graph can't be drawn in 3D, in plain words; None if it can."""
    configs = fixtures.hf_configs()
    model = _model_name(g)
    missing = arch_3d.missing_dims(g, configs.get(model))
    if not missing:
        return None
    tech = _method_name(g, techniques)
    if model.strip().lower() in NO_MODEL:
        return f"**{tech}**: the paper doesn't name one base model, so there are no layer or head numbers to draw."
    what = "no layer or head numbers" if len(missing) >= 4 else "missing " + ", ".join(missing)
    return (f"**{tech}** on **{model}**: {what}. The paper doesn't state them, and none of the stored "
            "Hugging Face configs matches this model.")


def _view_3d(graphs: list[ArchitectureGraph], key: str, techniques: dict[str, str] | None = None) -> None:
    """Rotatable 3D model(s), to one scale, with each method's effect on the KV cache."""
    configs = fixtures.hf_configs()
    specs = [arch_3d.spec_from_graph(g, configs.get(_model_name(g))) for g in graphs]
    if not all(specs):
        reasons = [r for g in graphs if (r := why_not_3d(g, techniques))]
        st.info("\n\n".join(["Can't draw this in 3D, because the base model's size is unknown."] + reasons))
        st.caption("Closed models (e.g. PaLM, Chinchilla) have no public config. For a public model, add its "
                   "config.json to evals/hf_configs.json. The diagram tab still shows the extracted graph.")
        return
    c1, c2, _ = st.columns([2, 2, 1])
    seq_len = c1.select_slider("Context length (tokens)", options=[4096, 8192, 16384, 32768, 65536, 131072],
                               value=32768, key=f"seq_{key}")
    budget = c2.select_slider("Assumed budget when the paper gives none (tokens)",
                              options=[256, 512, 1024, 2048, 4096], value=2048, key=f"budget_{key}")
    fig, summary = arch_3d.figure(specs, seq_len, budget)
    st.plotly_chart(fig, use_container_width=True, key=f"fig_{key}")
    st.caption("Drag to rotate, scroll to zoom, hover any block for its numbers. Blue = attention, green = MLP "
               "(half scale), red = KV cache kept, orange = quantized, grey ghost = dropped or merged away. "
               "Widths and depths share one scale across the models shown, so a GQA model's cache really is thinner.")
    st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)


def render(graphs: list[ArchitectureGraph] | None = None, techniques: dict[str, str] | None = None) -> None:
    """techniques: paper id -> the paper's main technique (first extracted method), used to label graphs."""
    sample = not graphs
    graphs = [with_config(g) for g in (graphs or fixtures.arch_graphs_kv())]
    labels = dropdown_labels(graphs, techniques)

    st.caption(
        "Sample graphs drawn by hand to preview the view (fixtures/)." if sample else
        f"{len(graphs)} graphs extracted from the papers by the architecture pass. Layer and head numbers come "
        "from the paper, or from the base model's Hugging Face config when the paper doesn't state them "
        "(the base_model node says which)."
    )
    mode = st.radio("View", ["Single paper", "Compare two papers"], horizontal=True)

    if mode == "Single paper":
        choice = st.selectbox("Technique", list(labels))
        g = labels[choice]
        tab_3d, tab_dot = st.tabs(["3D model", "Diagram and details"])
        with tab_3d:
            _view_3d([g], f"one_{g.paper_id}", techniques)
        with tab_dot:
            col_diagram, col_info = st.columns([3, 2])
            with col_diagram:
                st.graphviz_chart(arch_viz.to_dot(g), use_container_width=True)
            with col_info:
                st.markdown(f"**Technique:** {_method_name(g, techniques)} · **Paper:** `{g.paper_id}`")
                method = arch_viz.node_by_type(g, "kv_method")
                if method:
                    st.dataframe(
                        pd.DataFrame(arch_viz.params(method).items(), columns=["setting", "value"]),
                        hide_index=True, use_container_width=True,
                    )
                _memory_panel([g], techniques)
                _config_check(g)
    else:
        c1, c2 = st.columns(2)
        names = list(labels)
        a_name = c1.selectbox("Technique A", names, index=0)
        b_name = c2.selectbox("Technique B", names, index=min(1, len(names) - 1))
        a, b = labels[a_name], labels[b_name]
        tab_3d, tab_dot = st.tabs(["3D side by side", "Diagrams and differences"])
        with tab_3d:
            _view_3d([a, b], f"cmp_{a.paper_id}_{b.paper_id}", techniques)
        with tab_dot:
            rows, hl_a, hl_b = arch_viz.diff_graphs(a, b)
            d1, d2 = st.columns(2)
            with d1:
                st.graphviz_chart(arch_viz.to_dot(a, hl_a), use_container_width=True)
            with d2:
                st.graphviz_chart(arch_viz.to_dot(b, hl_b), use_container_width=True)
            st.markdown("🟧 changed setting (marked `*`) · 🟩 component only in that paper")
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            else:
                st.info("No differences found.")
            _memory_panel([a, b], techniques)


def _memory_panel(graphs: list[ArchitectureGraph], techniques: dict[str, str] | None = None) -> None:
    st.markdown("**KV-cache memory (batch 1, fp16)**")
    seq_len = st.select_slider(
        "Context length (tokens)", options=[4096, 8192, 16384, 32768, 65536, 131072],
        value=32768, key=f"seq_{'_'.join(g.paper_id for g in graphs)}",
    )
    data = []
    for g in graphs:
        name = _method_name(g, techniques)
        full = arch_viz.base_kv_bytes(g, seq_len)
        comp = arch_viz.compressed_kv_bytes(g, seq_len)
        if full is not None:
            data.append({"paper": name, "cache": "full", "GB": full / 1024**3})
        if comp is not None:
            data.append({"paper": name, "cache": "compressed (est.)", "GB": comp / 1024**3})
    if not data:
        names = ", ".join(_method_name(g, techniques) for g in graphs)
        st.info(f"No memory estimate for {names}: it needs the base model's layers, KV heads and head size, "
                "and they were not found (see the 3D tab for why).")
        return
    fig = px.bar(pd.DataFrame(data), x="paper", y="GB", color="cache", barmode="group", height=260)
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Compressed size is estimated only when the budget is a % of tokens or a bit-width.")


def _config_check(g: ArchitectureGraph) -> None:
    configs = fixtures.hf_configs()
    model = _model_name(g)
    if model not in configs:
        st.caption(f"No Hugging Face reference config for {model}.")
        return
    st.markdown(f"**Check vs. Hugging Face config ({model})**")
    rows = arch_viz.check_against_config(g, configs[model])
    df = pd.DataFrame(rows)
    df["match"] = df["match"].map({True: "✅", False: "❌"})
    st.dataframe(df, hide_index=True, use_container_width=True)
