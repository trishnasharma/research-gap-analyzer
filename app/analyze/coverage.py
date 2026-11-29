"""Build the method x dataset coverage matrix from paper records. Owner: Person B."""
from app.schemas import CellStatus, CoverageCell, PaperRecord


def build(records: list[PaperRecord]) -> list[CoverageCell]:
    methods = sorted({m.value for r in records for m in r.methods})
    datasets = sorted({d.value for r in records for d in r.datasets})
    cells = []
    for m in methods:
        for d in datasets:
            ids = [
                r.paper_id
                for r in records
                if any(x.value == m for x in r.methods) and any(x.value == d for x in r.datasets)
            ]
            status = CellStatus.covered if ids else CellStatus.unverified_empty
            cells.append(CoverageCell(method=m, dataset=d, paper_ids=ids, status=status))
    return cells
