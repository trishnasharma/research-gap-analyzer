"""Gap cards tab: filter by type and confidence, show evidence (owner: Person C)."""
import streamlit as st

from app.schemas import GapCard


def filter_cards(cards: list[GapCard], types: list[str], min_confidence: float) -> list[GapCard]:
    """Cards of the chosen types at or above min_confidence, most confident first."""
    keep = [c for c in cards if c.gap_type in types and c.confidence >= min_confidence]
    return sorted(keep, key=lambda c: -c.confidence)


VERDICT_ICON = {"supported": ":green[supported]", "partly": ":orange[partly supported]",
                "unsupported": ":red[unsupported]"}


def verdict_counts(cards: list[GapCard], judge: dict[str, dict]) -> dict[str, int]:
    """How many cards got each judge verdict ("not judged" for cards missing from the report)."""
    out: dict[str, int] = {}
    for c in cards:
        v = (judge.get(c.gap_id) or {}).get("verdict") or "not judged"
        out[v] = out.get(v, 0) + 1
    return out


def render(cards: list[GapCard], judge_report: list[dict] | None = None) -> None:
    if not cards:
        st.info("No gap cards yet.")
        return
    judge = {r["gap_id"]: r for r in judge_report or [] if r.get("gap_id")}
    all_types = sorted({c.gap_type for c in cards})
    c1, c2, c3 = st.columns([2, 2, 1])
    types = c1.multiselect("Gap type", all_types, default=all_types)
    counts = verdict_counts(cards, judge)
    verdicts = c2.multiselect("Judge verdict", list(counts), default=list(counts),
                              format_func=lambda v: f"{v} ({counts[v]})")
    min_conf = c3.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)
    shown = [c for c in filter_cards(cards, types, min_conf)
             if ((judge.get(c.gap_id) or {}).get("verdict") or "not judged") in verdicts]
    st.caption(f"{len(shown)} of {len(cards)} cards")
    for card in shown:
        row = judge.get(card.gap_id)
        with st.container(border=True):
            st.markdown(f"**{card.claim}**")
            st.caption(f"{card.gap_type} · confidence {card.confidence:.0%}"
                       + (f" · {card.feasibility}" if card.feasibility else ""))
            st.progress(card.confidence)
            if row:
                st.markdown(f"Judge: **{VERDICT_ICON.get(row.get('verdict'), row.get('verdict'))}**"
                            + (f" — {row['reason']}" if row.get("reason") else ""))
            for ev in card.evidence:
                st.markdown(f"> {ev.quote}  \n— `{ev.paper_id}`")
            if card.contradicting_paper_ids:
                st.warning("Contradicting papers: " + ", ".join(card.contradicting_paper_ids))
