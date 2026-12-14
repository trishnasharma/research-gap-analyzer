"""Overview: headline numbers, any coverage matrix next to a gap card, results and run log (owner: Person C).

Matches the demo mock-up: one screen goes from a field of papers to a specific, cited gap.
"""
import textwrap

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.run_data import RunData, evidence_for, matrix_title, total_cost


TOP_ROWS = 12          # coverage rows shown before "Show all rows"
TOP_COLS = 10          # coverage columns shown before "Show all columns"
CONTEXT_BUCKETS = ["<=4k", "4k-16k", "16k-64k", "64k-256k", ">256k"]   # app.analyze.coverage.bucket_context


def order_columns(cols: list[str]) -> list[str]:
    """Context buckets in size order; anything else as the matrix gives it."""
    if cols and all(c in CONTEXT_BUCKETS for c in cols):
        return sorted(cols, key=CONTEXT_BUCKETS.index)
    return cols


def wrap_label(name: str, width: int = 28, max_lines: int = 3) -> str:
    """A heatmap axis label broken over lines, cut with "…" after max_lines. Hover shows the full name."""
    return "<br>".join(textwrap.wrap(name, width, max_lines=max_lines, placeholder=" …")) or name


def _fmt(v, pattern="{}", missing="—"):
    return missing if v is None else pattern.format(v)


def pct(v) -> str:
    """99.5 -> "99.5%", 100.0 -> "100%": one decimal so 99.5% is not shown as 100%."""
    return "—" if v is None else ("100%" if v >= 100 else f"{v:.1f}%")


def kpi_row(data: RunData) -> None:
    k = data.kpis
    cols = st.columns(4)
    cols[0].metric("papers", _fmt(k.get("papers")))
    cols[1].metric("quotes grounded", pct(k.get("grounded_pct")))
    cols[2].metric("gap cards", _fmt(k.get("gap_cards")))
    cols[3].metric("run cost", _fmt(k.get("cost_usd"), "${:.2f}"), help="Total of the cost column in the Run log tab")


def top_values(cells, attr: str, limit: int) -> list[str]:
    """Matrix rows (attr="method") or columns (attr="dataset") ordered by how many papers they cover,
    most first, at most `limit`. Ties keep matrix order."""
    papers: dict[str, set] = {}
    for c in cells:
        papers.setdefault(getattr(c, attr), set()).update(c.paper_ids)
    return sorted(papers, key=lambda v: -len(papers[v]))[:limit]


def top_rows(cells, limit: int = TOP_ROWS) -> list[str]:
    return top_values(cells, "method", limit)


def top_cols(cells, limit: int = TOP_COLS) -> list[str]:
    return top_values(cells, "dataset", limit)


def with_total(run_log: list[dict]) -> pd.DataFrame:
    """The run log with a final 'total' row summing seconds and cost."""
    df = pd.DataFrame(run_log)
    total = {"stage": "total", "status": "", "detail": ""}
    if "seconds" in df:
        total["seconds"] = round(pd.to_numeric(df["seconds"], errors="coerce").sum(), 1)
    if "cost_usd" in df:
        total["cost_usd"] = total_cost(run_log)
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


def card_view(card, judge_row=None) -> None:
    st.markdown(f"**{card.claim}**")
    tags = [f"`{card.gap_type}`", f"`{card.verification}`", f"confidence **{card.confidence:.0%}**"]
    st.markdown(" · ".join(tags))
    for ev in card.evidence:
        st.markdown(f"> {ev.quote}  \n— `{ev.paper_id}`")
    if card.feasibility:
        st.caption(f"Feasibility: {card.feasibility}")
    if judge_row:
        st.caption(f"Judge: {judge_row.get('verdict')} — {judge_row.get('reason', '')}")


def coverage_panel(data: RunData) -> None:
    if not data.matrices:
        st.info("This run has no coverage matrices (the compare stage was skipped or failed).")
        return
    names = list(data.matrices)
    default = names.index("technique_x_context") if "technique_x_context" in names else 0
    name = st.selectbox("Matrix", names, index=default, format_func=matrix_title)
    cells = data.matrices[name]
    left, right = st.columns([3, 2])
    with left:
        if not cells:
            st.info("Empty matrix: no paper reports both a technique and a value for this column.")
        else:
            df = pd.DataFrame([{"row": c.method, "col": c.dataset, "papers": len(c.paper_ids)} for c in cells])
            all_cols = list(dict.fromkeys(c.dataset for c in cells))
            all_rows = list(dict.fromkeys(c.method for c in cells))
            t1, t2 = st.columns(2)
            show_all = len(all_rows) <= TOP_ROWS or t1.checkbox(
                f"Show all {len(all_rows)} rows", key=f"ov_all_{data.label}_{name}")
            show_all_cols = len(all_cols) <= TOP_COLS or t2.checkbox(
                f"Show all {len(all_cols)} columns", key=f"ov_allc_{data.label}_{name}")
            rows = all_rows if show_all else top_rows(cells)
            keep = set(all_cols if show_all_cols else top_cols(cells))
            cols = order_columns([c for c in all_cols if c in keep])
            m = df.pivot(index="row", columns="col", values="papers").reindex(index=rows, columns=cols)
            fig = px.imshow(m, text_auto=True, color_continuous_scale="Blues", aspect="auto")
            fig.update_layout(xaxis_title=None, yaxis_title=None, coloraxis_showscale=False,
                              margin=dict(l=0, r=0, t=10, b=0), height=80 + 45 * len(m))
            fig.update_yaxes(tickvals=rows, ticktext=[wrap_label(r) for r in rows])
            if len(cols) <= TOP_COLS:            # every column named; more than that and plotly thins them out
                fig.update_xaxes(tickvals=cols, ticktext=[wrap_label(c, 18) for c in cols])
            st.plotly_chart(fig, use_container_width=True)
            parts = ([] if show_all else [f"{len(rows)} rows"]) + ([] if show_all_cols else [f"{len(cols)} columns"])
            note = f"Showing the {' and '.join(parts)} used by the most papers. " if parts else ""
            st.caption(note + "0 = empty cell: a candidate gap, not a confirmed one until verified.")
            c1, c2 = st.columns(2)
            row = c1.selectbox("Row", list(m.index), key=f"ov_row_{data.label}_{name}")
            col = c2.selectbox("Column", cols, key=f"ov_col_{data.label}_{name}")
            cell = next((c for c in cells if c.method == row and c.dataset == col), None)
            if cell:
                st.caption(f"Status: `{cell.status.value}` · {len(cell.paper_ids)} paper(s)")
                for pid in cell.paper_ids:
                    quotes = evidence_for(data.records, pid, row, col)
                    with st.expander(pid, expanded=bool(quotes) and len(cell.paper_ids) <= 3):
                        for value, quote, section in quotes:
                            st.markdown(f"> {quote}  \n— {value}, {section}")
                        if not quotes:
                            st.caption("No quotes stored for this paper in this source.")
    with right:
        st.markdown("**Gap card**")
        related = [c for c in data.cards if any(r in {x.method for x in cells} for r, _ in c.cells)] or data.cards
        if not related:
            st.info("No gap cards in this run.")
        else:
            judge = {r["gap_id"]: r for r in data.judge_report}
            best = sorted(related, key=lambda c: -c.confidence)
            pick = st.selectbox("Card", range(len(best)), format_func=lambda i: best[i].claim[:70],
                                key=f"ov_card_{data.label}_{name}")
            with st.container(border=True):
                card_view(best[pick], judge.get(best[pick].gap_id))


def results_panel(data: RunData) -> None:
    if data.results:
        st.dataframe(pd.DataFrame(data.results).rename(
            columns={"metric": "Metric", "ours": "Ours", "baseline": "Baseline (one prompt)"}),
            hide_index=True, use_container_width=True)
    else:
        st.info("No eval results for this run yet. They appear after the eval scripts run on it "
                "(extraction F1 vs. the golden set, verifier ablation, architecture accuracy, peer ratings).")
    if data.baseline:
        with st.expander(f"Single-prompt baseline: {len(data.baseline)} gaps"):
            for g in data.baseline:
                st.markdown(f"- {g}")


def run_log_panel(data: RunData) -> None:
    if data.info:
        i = data.info
        st.caption(f"Topic: {i.get('topic') or '—'} · tier: {i.get('tier') or '—'} · finished: {i.get('finished') or '—'}")
        if i.get("models"):
            st.caption("Models: " + ", ".join(f"{r} = {m}" for r, m in i["models"].items()))
    if data.run_log:
        table = with_total(data.run_log)
        st.dataframe(table, hide_index=True, use_container_width=True,
                     height=36 * (len(table) + 1) + 3)          # tall enough that the total row shows
    else:
        st.info("No run log.")
