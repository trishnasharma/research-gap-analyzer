"""Dashboard (owner: Person C).

Run: streamlit run ui/streamlit_app.py

Step 1 (landing): pick a research area from app.topics.TOPICS; each card shows that topic's latest
finished run. Step 2: the dashboard for that topic's latest run. The sidebar can switch to an older
run of the topic (or any run). `?topic=<slug>` deep-links to a topic, `?topic=dummy` to the preview
with made-up data. Runs are folders under data/runs/ made by `python -m app.orchestrator ...`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.topics import TOPICS, find_topic
from ui.run_data import RUNS_DIR, list_runs, load_demo, load_run, runs_by_topic
from ui.views import architecture, gap_cards, landing, overview

st.set_page_config(page_title="Research Gap Analyzer", layout="wide")

DUMMY = landing.DUMMY


def _from_query() -> str | None:
    q = st.query_params.get("topic")
    if q == DUMMY:
        return DUMMY
    t = find_topic(q)
    return t.slug if t else None


def go(slug: str | None) -> None:
    """Switch to a topic (or back to the landing view with None) and rerun."""
    st.session_state.topic = slug
    if slug:
        st.query_params["topic"] = slug
    else:
        st.query_params.clear()
    st.rerun()


if "topic" not in st.session_state:
    st.session_state.topic = _from_query()

groups = runs_by_topic()
with st.sidebar:
    if st.button("Reload runs"):
        st.rerun()

slug = st.session_state.topic
if slug is None:
    picked = landing.render(groups)
    if picked:
        go(picked)
    if not list_runs():
        st.caption(f"No runs in {RUNS_DIR.relative_to(RUNS_DIR.parent.parent)} yet. A free offline run: "
                   "`python -m app.orchestrator --fixtures`")
    st.stop()

topic = TOPICS.get(slug)
head, back = st.columns([5, 1], vertical_alignment="center")
with back:
    if st.button("← Change topic", width="stretch"):
        go(None)

if slug == DUMMY:
    data = load_demo()
    head.title("Research Gap Analyzer")
    st.warning("**Dummy data.** Every number, paper id and quote on this screen is made up, to preview "
               "the interface. Use **Change topic** to pick a research area with real runs.")
else:
    topic_runs = groups.get(slug, [])
    with st.sidebar:
        st.header("Advanced")
        show_all = st.toggle("Show all runs", help="Also list runs of other topics")
        runs = list_runs() if show_all else topic_runs
        names = [r.name for r in runs]
        default = names.index(topic_runs[0].name) if topic_runs else 0
        choice = st.selectbox("Run", names, index=default,
                              help="Defaults to the newest finished run of this topic") if names else None
    head.title(topic.name)
    if choice is None:
        st.info(f"No run yet for **{topic.name}**. Start one with "
                f"`python -m app.orchestrator --topic \"{topic.name}\"`, then press **Reload runs**.")
        st.stop()
    data = load_run(next(r for r in runs if r.name == choice))
    note = " (latest)" if topic_runs and choice == topic_runs[0].name else ""
    st.caption(f"Research Gap Analyzer · run `{data.label}`{note} · {data.info.get('topic') or ''}"
               f" · finished {landing.fmt_date(data.info.get('finished'))}")

overview.kpi_row(data)
tab_cov, tab_gaps, tab_arch, tab_res, tab_log = st.tabs(
    ["Coverage", "Gap cards", "Architectures", "Results", "Run log"])

with tab_cov:
    overview.coverage_panel(data)
with tab_arch:
    run_topic = find_topic(data.info.get("topic"))
    if data.graphs:
        architecture.render(data.graphs, {r.paper_id: r.methods[0].value for r in data.records if r.methods})
    elif data.is_dummy or (run_topic and run_topic.kv_profile):
        st.caption("This source has no architecture graphs yet; showing the sample KV-cache models from fixtures/.")
        architecture.render()
    else:
        st.caption("No architecture graphs for this run yet.")
with tab_gaps:
    gap_cards.render(data.cards, data.judge_report)
with tab_res:
    overview.results_panel(data)
with tab_log:
    overview.run_log_panel(data)
