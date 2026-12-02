from app import fixtures
from ui.views.coverage import cell_evidence
from ui.views.gap_cards import filter_cards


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
