from app import fixtures
from ui.views.coverage import cell_evidence
from ui.views.gap_cards import filter_cards
from ui.views.overview import wrap_label


def test_cell_evidence_returns_quotes_for_covered_cell():
    records = fixtures.records()
    rows = cell_evidence(records, "H2O", "LongBench")
    assert [r["paper_id"] for r in rows] == ["sample:1", "sample:4"]
    assert rows[0]["dataset_quote"] == "We report results on LongBench."
    assert cell_evidence(records, "H2O", "no-such-dataset") == []


def test_filter_cards_by_type_and_confidence():
    cards = fixtures.gap_cards()
    assert [c.gap_id for c in filter_cards(cards, ["structural", "stated"], 0.0)] == ["g2", "g1"]
    assert [c.gap_id for c in filter_cards(cards, ["structural", "stated"], 0.65)] == ["g2"]
    assert filter_cards(cards, ["temporal"], 0.0) == []


def test_wrap_label_breaks_long_names_and_keeps_short_ones():
    assert wrap_label("H2O") == "H2O" and wrap_label("<=4k") == "<=4k"
    lines = wrap_label("Attention-shift tolerant eviction indicator (mean + variance)").split("<br>")
    assert 1 < len(lines) <= 3 and all(len(x) <= 28 for x in lines)
    cut = wrap_label("word " * 40).split("<br>")
    assert len(cut) == 3 and cut[-1].endswith("…")
