import asyncio
import csv
import json

from app import orchestrator
from evals import human_checks as hc
from tests.test_orchestrator import _ctx


def _run(tmp_path):
    asyncio.run(orchestrator.run(_ctx(tmp_path, run_id="r1"), orchestrator.fixture_papers()))
    return tmp_path / "r1"


def _fill(path, column_values):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    for row, vals in zip(rows, column_values):
        row.update(vals)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def test_judge_sheet_hides_verdicts_and_agreement(tmp_path):
    run = _run(tmp_path)
    sheet = tmp_path / "sheet.csv"
    assert hc.judge_sheet(run, sheet, n=30) == 4
    header = next(csv.reader(sheet.open(encoding="utf-8")))
    assert header == ["gap_id", "claim", "quotes", "your_verdict", "notes"]       # no judge verdict shown
    _fill(sheet, [{"your_verdict": v} for v in ("supported", "supported", "partly", "")])
    r = hc.judge_agreement(run, sheet)
    assert r["n"] == 3 and r["accuracy"] == round(2 / 3, 3)    # replay judge says "supported" for all


def test_peer_form_is_blind_and_scores(tmp_path):
    run = _run(tmp_path)
    form, key = hc.peer_form(run, tmp_path / "h", per_system=8)
    k = json.loads(key.read_text())
    assert sorted(set(k.values())) == ["baseline", "ours"] and len(k) == 4 + 2
    header = next(csv.reader(form.open(encoding="utf-8")))
    assert "system" not in header and header[:3] == ["id", "gap", "support given"]
    rows = list(csv.DictReader(form.open(encoding="utf-8")))
    r1, r2 = tmp_path / "r1.csv", tmp_path / "r2.csv"
    for path, ours, base in ((r1, 4, 2), (r2, 3, 3)):
        path.write_text(form.read_text(encoding="utf-8"), encoding="utf-8")
        _fill(path, [{c: str(ours if k[r["id"]] == "ours" else base) for c in hc.CRITERIA} for r in rows])
    s = hc.peer_score(key, [r1, r2])
    assert s["raters"] == 2 and s["mean"]["ours"]["usefulness"] == 3.5 and s["mean"]["baseline"]["usefulness"] == 2.5
    assert s["raters_preferring_ours"]["usefulness"] == 1
