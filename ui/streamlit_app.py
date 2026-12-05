"""Dashboard (owner: Person C).

Run: streamlit run ui/streamlit_app.py

Data source (sidebar): DUMMY data to preview the interface, or any finished run folder under
data/runs/ (made by `python -m app.orchestrator ...`, including the free `--fixtures` run).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from ui.run_data import RUNS_DIR, list_runs, load_demo, load_run
from ui.views import architecture, gap_cards, overview

st.set_page_config(page_title="Research Gap Analyzer", layout="wide")

DUMMY = "Dummy data (preview)"
runs = list_runs()
with st.sidebar:
    st.header("Data")
    choice = st.selectbox("Source", [DUMMY] + [r.name for r in runs])
    if not runs:
        st.caption(f"No runs in {RUNS_DIR.relative_to(RUNS_DIR.parent.parent)} yet. A free offline run: "
                   "`python -m app.orchestrator --fixtures`")
    if st.button("Reload runs"):
        st.rerun()

data = load_demo() if choice == DUMMY else load_run(RUNS_DIR / choice)

st.title("Research Gap Analyzer")
if data.is_dummy:
    st.warning("**Dummy data.** Every number, paper id and quote on this screen is made up, to preview "
               "the interface. Pick a run folder in the sidebar for real output.")
else:
    st.caption(f"Run `{data.label}` · {data.info.get('topic') or ''}")

overview.kpi_row(data)
tab_cov, tab_arch, tab_gaps, tab_res, tab_log = st.tabs(
    ["Coverage", "Architectures", "Gap cards", "Results", "Run log"])

with tab_cov:
    overview.coverage_panel(data)
with tab_arch:
    if data.graphs:
        architecture.render(data.graphs)
    else:
        st.caption("This source has no architecture graphs yet; showing the sample KV-cache models from fixtures/.")
        architecture.render()
with tab_gaps:
    gap_cards.render(data.cards)
with tab_res:
    overview.results_panel(data)
with tab_log:
    overview.run_log_panel(data)
