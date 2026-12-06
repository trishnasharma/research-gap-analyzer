"""Landing view: step 1 of the dashboard, pick a research area (owner: Person C).

One card per topic in app.topics.TOPICS, with the headline numbers of that topic's latest finished
run. `render` returns the slug the user picked this rerun (or DUMMY for the preview), else None.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

from app.topics import TOPICS
from ui.run_data import run_card

DUMMY = "dummy"          # pseudo-topic: the made-up preview data


def fmt_date(iso: Optional[str]) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%b %d, %Y") if iso else "—"
    except ValueError:
        return iso


def card_stats(runs: list[Path]) -> Optional[dict]:
    """Numbers for a topic card from its newest run; None if the topic has no run yet."""
    return run_card(runs[0]) if runs else None


def render(groups: dict[str, list[Path]]) -> Optional[str]:
    st.title("Research Gap Analyzer")
    st.markdown("Pick a research area to see what its papers cover, where the gaps are, "
                "and the quotes behind each gap.")
    picked = None
    cols = st.columns(len(TOPICS))
    for col, topic in zip(cols, TOPICS.values()):
        runs = groups.get(topic.slug, [])
        stats = card_stats(runs)
        with col.container(border=True):
            st.subheader(topic.name)
            st.write(topic.description)
            if stats:
                m = st.columns(3)
                m[0].metric("papers", stats["papers"] if stats["papers"] is not None else "—")
                m[1].metric("gap cards", stats["gap_cards"] if stats["gap_cards"] is not None else "—")
                m[2].metric("run cost", "—" if stats["cost_usd"] is None else f"${stats['cost_usd']:.2f}")
                st.caption(f"Latest run `{stats['run']}` · finished {fmt_date(stats['finished'])}"
                           + (f" · {len(runs)} runs" if len(runs) > 1 else ""))
            else:
                st.info("No run yet.")
            if st.button("Explore gaps", key=f"pick_{topic.slug}", type="primary",
                         width="stretch"):
                picked = topic.slug
    st.write("")
    if st.button("Preview with dummy data", type="tertiary", help="Made-up numbers, to see the interface"):
        picked = DUMMY
    return picked
