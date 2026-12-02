"""Dashboard (owner: Person C). Runs on fixtures/ until the real pipeline writes to Postgres.

Run: streamlit run ui/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app import fixtures
from app.analyze import coverage
from ui.views import architecture, gap_cards
from ui.views import coverage as coverage_view

st.set_page_config(page_title="Research Gap Analyzer", layout="wide")
st.title("Research Gap Analyzer")
st.caption("Showing synthetic sample data from fixtures/")

records = fixtures.records()
cells = coverage.build(records)

tab_cov, tab_arch, tab_gaps = st.tabs(["Coverage matrix", "Architectures", "Gap cards"])

with tab_cov:
    coverage_view.render(records, cells)

with tab_arch:
    architecture.render()

with tab_gaps:
    gap_cards.render(fixtures.gap_cards())
