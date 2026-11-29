from app import fixtures
from app.analyze import coverage
from app.schemas import CellStatus


def test_coverage_finds_empty_cells():
    cells = coverage.build(fixtures.records())
    by_key = {(c.method, c.dataset): c for c in cells}
    assert by_key[("StreamingLLM", "Needle-in-a-Haystack")].status == CellStatus.unverified_empty
    assert set(by_key[("H2O", "LongBench")].paper_ids) == {"sample:1", "sample:4"}
