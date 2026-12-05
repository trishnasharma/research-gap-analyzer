"""Exporting runs to results/ (app/export_results.py) and reading them back in the dashboard."""
import asyncio

from app import orchestrator
from app.export_results import export
from tests.test_orchestrator import _ctx
from ui.run_data import list_runs, load_run


def test_export_keeps_dashboard_files_and_drops_paper_text(tmp_path):
    runs, results = tmp_path / "runs", tmp_path / "results"
    asyncio.run(orchestrator.run(_ctx(runs, run_id="r1"), orchestrator.fixture_papers()))
    files = export(runs / "r1", results)
    names = {f.relative_to(results / "r1").as_posix() for f in files}
    assert {"summary.json", "compare.json", "judge.json", "usage.jsonl"} <= names
    assert any(n.startswith("extract/") for n in names)
    assert not any(n.startswith(("parse/", "verify/", "facets/")) for n in names)
    a, b = load_run(runs / "r1"), load_run(results / "r1")
    assert (b.kpis, len(b.cards), len(b.records), set(b.matrices)) == (a.kpis, len(a.cards), len(a.records), set(a.matrices))
    export(runs / "r1", results)                                   # re-export replaces cleanly
    assert list_runs(results) == [results / "r1"]
