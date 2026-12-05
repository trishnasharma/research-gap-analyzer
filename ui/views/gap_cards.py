"""Gap cards tab: filter by type and confidence, show evidence (owner: Person C)."""
import streamlit as st

from app.schemas import GapCard


def filter_cards(cards: list[GapCard], types: list[str], min_confidence: float) -> list[GapCard]:
    """Cards of the chosen types at or above min_confidence, most confident first."""
    keep = [c for c in cards if c.gap_type in types and c.confidence >= min_confidence]
    return sorted(keep, key=lambda c: -c.confidence)


def render(cards: list[GapCard]) -> None:
    if not cards:
        st.info("No gap cards yet.")
        return
    all_types = sorted({c.gap_type for c in cards})
    c1, c2 = st.columns([2, 1])
    types = c1.multiselect("Gap type", all_types, default=all_types)
    min_conf = c2.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)
    shown = filter_cards(cards, types, min_conf)
    st.caption(f"{len(shown)} of {len(cards)} cards")
    for card in shown:
        with st.container(border=True):
            st.markdown(f"**{card.claim}**")
            st.caption(f"{card.gap_type} · confidence {card.confidence:.0%}"
                       + (f" · {card.feasibility}" if card.feasibility else ""))
            st.progress(card.confidence)
            for ev in card.evidence:
                st.markdown(f"> {ev.quote}  \n— `{ev.paper_id}`")
            if card.contradicting_paper_ids:
                st.warning("Contradicting papers: " + ", ".join(card.contradicting_paper_ids))
