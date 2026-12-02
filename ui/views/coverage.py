"""Coverage tab: method x dataset heatmap with drill-down to papers and quotes (owner: Person C)."""
import pandas as pd
import plotly.express as px
import streamlit as st

from app.analyze import coverage
from app.schemas import CoverageCell, PaperRecord


def cell_evidence(records: list[PaperRecord], method: str, dataset: str) -> list[dict]:
    """One row per paper in the cell, with the quotes that put it there."""
    rows = []
    for r in records:
        m = next((x for x in r.methods if x.value == method), None)
        d = next((x for x in r.datasets if x.value == dataset), None)
        if m and d:
            rows.append({"paper_id": r.paper_id, "method_quote": m.evidence.quote,
                         "method_section": m.evidence.section, "dataset_quote": d.evidence.quote,
                         "dataset_section": d.evidence.section})
    return rows


def render(records: list[PaperRecord], cells: list[CoverageCell] | None = None) -> None:
    cells = cells if cells is not None else coverage.build(records)
    if not cells:
        st.info("No records yet.")
        return
    df = pd.DataFrame([{"method": c.method, "dataset": c.dataset, "papers": len(c.paper_ids)} for c in cells])
    methods = sorted(df["method"].unique())
    shown = st.multiselect("Methods", methods, default=methods)
    matrix = df[df["method"].isin(shown)].pivot(index="method", columns="dataset", values="papers")
    fig = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues", aspect="auto")
    fig.update_layout(xaxis_title="Dataset", yaxis_title="Method", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**0 = empty cell.** Not a gap until verified (retrieval miss? naming mismatch? closed later?).")

    st.markdown("**Open a cell**")
    c1, c2 = st.columns(2)
    method = c1.selectbox("Method", shown or methods, key="cov_method")
    dataset = c2.selectbox("Dataset", sorted(df["dataset"].unique()), key="cov_dataset")
    cell = next((c for c in cells if c.method == method and c.dataset == dataset), None)
    if cell:
        st.caption(f"Status: `{cell.status.value}` · {len(cell.paper_ids)} paper(s)")
    rows = cell_evidence(records, method, dataset)
    for row in rows:
        with st.container(border=True):
            st.markdown(f"`{row['paper_id']}`")
            st.markdown(f"> {row['method_quote']}  \n— method, {row['method_section']}")
            st.markdown(f"> {row['dataset_quote']}  \n— dataset, {row['dataset_section']}")
    if not rows:
        st.info("No paper tests this method on this dataset in the current records.")

    with st.expander("All empty cells"):
        st.dataframe(pd.DataFrame([c.model_dump() for c in cells if not c.paper_ids]), use_container_width=True)
