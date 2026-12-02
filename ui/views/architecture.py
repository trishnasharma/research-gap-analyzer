"""Architecture tab: diagrams, side-by-side diff, KV memory, and a config check (owner: Person C)."""
import pandas as pd
import plotly.express as px
import streamlit as st

from app import fixtures
from app.schemas import ArchitectureGraph
from ui import arch_viz


def _method_name(g: ArchitectureGraph) -> str:
    m = arch_viz.node_by_type(g, "kv_method")
    return arch_viz.params(m).get("name", g.paper_id) if m else g.paper_id


def _model_name(g: ArchitectureGraph) -> str:
    e = arch_viz.node_by_type(g, "embedding")
    return arch_viz.params(e).get("model", "?") if e else "?"


def render(graphs: list[ArchitectureGraph] | None = None) -> None:
    graphs = graphs or fixtures.arch_graphs_kv()
    labels = {f"{_method_name(g)} ({_model_name(g)})": g for g in graphs}

    st.caption(
        "Sample graphs are hand-drawn approximations for building the view. "
        "Real graphs will come from the extraction pipeline (Person B)."
    )
    mode = st.radio("View", ["Single paper", "Compare two papers"], horizontal=True)

    if mode == "Single paper":
        choice = st.selectbox("Paper", list(labels))
        g = labels[choice]
        tab_dot, tab_3d = st.tabs(["Diagram", "Tensor sizes (3D)"])
        with tab_dot:
            col_diagram, col_info = st.columns([3, 2])
            with col_diagram:
                st.graphviz_chart(arch_viz.to_dot(g), use_container_width=True)
            with col_info:
                st.markdown(f"**Paper:** `{g.paper_id}`")
                method = arch_viz.node_by_type(g, "kv_method")
                if method:
                    st.dataframe(
                        pd.DataFrame(arch_viz.params(method).items(), columns=["setting", "value"]),
                        hide_index=True, use_container_width=True,
                    )
                _memory_panel([g])
                _config_check(g)
        with tab_3d:
            _tensor_sizes(g)
    else:
        c1, c2 = st.columns(2)
        names = list(labels)
        a_name = c1.selectbox("Paper A", names, index=0)
        b_name = c2.selectbox("Paper B", names, index=min(1, len(names) - 1))
        a, b = labels[a_name], labels[b_name]
        rows, hl_a, hl_b = arch_viz.diff_graphs(a, b)
        with c1:
            st.graphviz_chart(arch_viz.to_dot(a, hl_a), use_container_width=True)
        with c2:
            st.graphviz_chart(arch_viz.to_dot(b, hl_b), use_container_width=True)
        st.markdown("🟧 changed setting (marked `*`) · 🟩 component only in that paper")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        else:
            st.info("No differences found.")
        _memory_panel([a, b])


def _tensor_sizes(g: ArchitectureGraph) -> None:
    config = fixtures.hf_configs().get(_model_name(g))
    c1, c2, _ = st.columns([2, 1, 2])
    seq_len = c1.select_slider(
        "Context length (tokens)", options=[4096, 8192, 16384, 32768, 65536, 131072],
        value=32768, key=f"seq3d_{g.paper_id}",
    )
    scale = c2.radio("Box scale", ["log", "sqrt"], horizontal=True, key=f"scale3d_{g.paper_id}",
                     help="log keeps small tensors visible; sqrt is closer to true proportions.")
    svg = arch_viz.to_3d_svg(g, config, seq_len=seq_len, scale=scale)
    st.image(svg, use_container_width=True)
    source = f"Hugging Face config for {_model_name(g)}" if config else "the extracted graph only"
    st.caption(
        f"Dimensions from {source}. Weight boxes are one decoder layer; the KV cache (red) covers all layers. "
        "The red slice is the share the method keeps, when its budget is a % of tokens or a bit-width."
    )


def _memory_panel(graphs: list[ArchitectureGraph]) -> None:
    st.markdown("**KV-cache memory (batch 1, fp16)**")
    seq_len = st.select_slider(
        "Context length (tokens)", options=[4096, 8192, 16384, 32768, 65536, 131072],
        value=32768, key=f"seq_{'_'.join(g.paper_id for g in graphs)}",
    )
    data = []
    for g in graphs:
        name = _method_name(g)
        full = arch_viz.base_kv_bytes(g, seq_len)
        comp = arch_viz.compressed_kv_bytes(g, seq_len)
        if full is not None:
            data.append({"paper": name, "cache": "full", "GB": full / 1024**3})
        if comp is not None:
            data.append({"paper": name, "cache": "compressed (est.)", "GB": comp / 1024**3})
    if not data:
        st.info("Not enough numbers extracted to estimate memory.")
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
