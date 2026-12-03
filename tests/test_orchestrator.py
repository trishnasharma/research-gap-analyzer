import asyncio
import json

from app import fixtures, orchestrator
from app.analyze import coverage
from app.providers.replay_provider import ReplayProvider


def _ctx(tmp_path, provider=None, run_id="r1", **kw):
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return orchestrator.RunContext(run_dir=run_dir, provider=provider or ReplayProvider(fixtures.records()),
                                   usage=orchestrator.UsageLog(run_dir / "usage.jsonl"), **kw)


def _run(ctx, papers=None):
    return asyncio.run(orchestrator.run(ctx, papers or orchestrator.fixture_papers()))


def test_fixture_run_reaches_the_end_offline(tmp_path):
    s = _run(_ctx(tmp_path))
    st = s["stages"]
    assert st["parse"]["done"] == st["extract"]["done"] == st["verify"]["done"] == 4
    assert st["compare"]["status"] == "ok"
    assert st["schema"]["status"] == "skipped" and st["judge"]["status"] == "skipped"
    assert st["gap_check"]["reason"].startswith("network search off")
    assert s["grounded_pct"] == 100.0 and s["items_dropped"] == 0
    assert s["cells"] == len(coverage.build(fixtures.records()))
    assert s["usage"]["calls"] == 4
    assert (tmp_path / "r1" / "summary.json").exists()
    assert len((tmp_path / "r1" / "usage.jsonl").read_text().splitlines()) == 4


def test_replayed_records_match_fixtures(tmp_path):
    _run(_ctx(tmp_path))
    out = orchestrator.VerifiedPaper(**json.loads((tmp_path / "r1" / "verify" / "sample_1.json").read_text()))
    expected = next(r for r in fixtures.records() if r.paper_id == "sample:1")
    assert out.record == expected


def test_resume_skips_finished_work(tmp_path):
    _run(_ctx(tmp_path))
    provider = ReplayProvider(fixtures.records())
    s = _run(_ctx(tmp_path, provider))
    assert provider.calls == 0
    assert s["stages"]["extract"]["cached"] == 4 and s["stages"]["compare"]["status"] == "cached"


def test_redo_also_redoes_later_stages(tmp_path):
    _run(_ctx(tmp_path))
    provider = ReplayProvider(fixtures.records())
    s = _run(_ctx(tmp_path, provider, redo={"extract"}))
    assert provider.calls == 4
    assert s["stages"]["parse"]["cached"] == 4
    assert s["stages"]["verify"]["done"] == 4 and s["stages"]["compare"]["status"] == "ok"


def test_one_failing_paper_does_not_stop_the_run(tmp_path):
    provider = ReplayProvider(fixtures.records(), fail_on={"sample:2"})
    s = _run(_ctx(tmp_path, provider))
    assert s["stages"]["extract"]["failed"] == 1 and s["stages"]["extract"]["done"] == 3
    assert "sample:2" in s["stages"]["extract"]["errors"]
    assert s["records_out"] == 3 and s["stages"]["compare"]["status"] == "ok"
    assert (tmp_path / "r1" / "extract_errors.json").exists()


def test_verifier_drops_quotes_not_in_the_paper():
    paper = orchestrator.fixture_papers()["sample:1"]
    record = next(r for r in fixtures.records() if r.paper_id == "sample:1").model_copy(deep=True)
    record.datasets[0].evidence.quote = "We also report results on MMLU."          # not in the paper
    record.methods[0].evidence.quote = ""                                           # no quote at all
    out = orchestrator.verify_quotes(paper, orchestrator.ExtractedPaper(record=record))
    reasons = {(d["field"], d["reason"]) for d in out.dropped}
    assert reasons == {("datasets", "quote not found in paper"), ("methods", "no quote")}
    assert len(out.record.datasets) == len(record.datasets) - 1 and out.record.methods == []


def test_cli_fixtures_run(tmp_path, capsys):
    assert orchestrator.main(["--fixtures", "--runs-dir", str(tmp_path), "--run-id", "cli"]) == 0
    out = capsys.readouterr().out
    assert "3 extract" in out and "Grounded quotes: 100.0%" in out


def test_cost_estimate_uses_price_table(tmp_path):
    log = orchestrator.UsageLog(tmp_path / "u.jsonl")
    from app.providers.base import LLMResult
    log.add("extract", "p", LLMResult(output={}, input_tokens=1_000_000, output_tokens=100_000,
                                      latency_ms=1, model="claude-sonnet-5-5"))
    assert log.totals()["cost_usd"] == 3.0          # $2 in + $1 out
