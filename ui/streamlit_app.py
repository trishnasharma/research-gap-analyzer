"""Dashboard (owner: Person C). Runs on fixtures/ until the real pipeline writes to Postgres.

Run: streamlit run ui/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.express as px
import streamlit as st

from app import fixtures
from app.analyze import coverage
from app.schemas import ArchitectureGraph

st.set_page_config(page_title="Research Gap Analyzer", layout="wide")
st.title("Research Gap Analyzer")
st.caption("Showing synthetic sample data from fixtures/")

records = fixtures.records()
cells = coverage.build(records)

tab_cov, tab_arch, tab_gaps = st.tabs(["Coverage matrix", "Architectures", "Gap cards"])

with tab_cov:
    df = pd.DataFrame([{"method": c.method, "dataset": c.dataset, "papers": len(c.paper_ids)} for c in cells])
    matrix = df.pivot(index="method", columns="dataset", values="papers")
    fig = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues", aspect="auto")
    fig.update_layout(xaxis_title="Dataset", yaxis_title="Method")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**0 = empty cell.** Not a gap until verified (retrieval miss? naming mismatch? closed later?).")
    st.dataframe(pd.DataFrame([c.model_dump() for c in cells if not c.paper_ids]), use_container_width=True)


def to_dot(g: ArchitectureGraph) -> str:
    lines = ["digraph G { rankdir=TB; node [shape=box, style=rounded];"]
    for n in g.nodes:
        label = n.type + "\n" + "\n".join(f"{p.key}={p.value}" for p in n.params)
        lines.append(f'"{n.id}" [label="{label}"];')
    for e in g.edges:
        lines.append(f'"{e.src}" -> "{e.dst}";')
    lines.append("}")
    return "\n".join(lines)


with tab_arch:
    graphs = fixtures.arch_graphs()
    cols = st.columns(len(graphs))
    for col, g in zip(cols, graphs):
        with col:
            st.subheader(g.paper_id)
            st.caption(f"{g.num_layers} x {g.repeated_block} · pos: {g.pos_encoding}")
            st.graphviz_chart(to_dot(g))
    # TODO(C): architecture diff view (nodes/params that differ between two papers)

with tab_gaps:
    for card in fixtures.gap_cards():
        with st.container(border=True):
            st.markdown(f"**{card.claim}**")
            st.caption(f"{card.gap_type} · confidence {card.confidence:.0%} · {card.feasibility or ''}")
            for ev in card.evidence:
                st.markdown(f"> {ev.quote}  \n— `{ev.paper_id}`")
