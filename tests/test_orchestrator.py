import asyncio
import json

from app import fixtures, orchestrator
from app.analyze import coverage
from app.providers.replay_provider import ReplayProvider


def _replay(**kw):
    return ReplayProvider(fixtures.records(), canned=fixtures.replay_canned(), **kw)


def _ctx(tmp_path, provider=None, run_id="r1", **kw):
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return orchestrator.RunContext(run_dir=run_dir, provider=provider or _replay(),
                                   usage=orchestrator.UsageLog(run_dir / "usage.jsonl"), **kw)


def _run(ctx, papers=None):
    return asyncio.run(orchestrator.run(ctx, papers or orchestrator.fixture_papers()))


def test_fixture_run_reaches_the_end_offline(tmp_path):
    s = _run(_ctx(tmp_path))
    st = s["stages"]
    assert st["parse"]["done"] == st["extract"]["done"] == st["verify"]["done"] == 4
    assert st["compare"]["status"] == "ok"
    assert st["schema"]["status"] == "ok" and st["judge"]["status"] == "ok"
    assert st["baseline"]["status"] == "ok" and s["baseline_gaps"] == 2
    assert set(s["matrices"]) >= {"technique_x_dataset", "technique_x_context", "technique_x_base_model",
                                  "technique_x_technique_family", "technique_x_inference_phase"}
    assert (tmp_path / "r1" / "judge_report.json").exists()
    assert "technique_family" in s["facets"]
    assert st["gap_check"]["reason"].startswith("network search off")
    assert s["grounded_pct"] == 100.0 and s["items_dropped"] == 0
    assert s["cells"] == len(coverage.build(fixtures.records()))
    assert st["facets"]["done"] == 4 and s["facet_items_dropped"] == 0
    assert s["facet_coverage"]["technique_family"] == 1.0 and s["facet_coverage"]["training_free"] == 0.0
    assert s["gap_cards"] == 4 and st["synthesize"]["status"] == "ok"
    # 1 schema + 4 extractions + 4 verifier + 4 facets + 4 gap cards + 4 judge + 1 baseline
    assert s["usage"]["calls"] == 22
    assert (tmp_path / "r1" / "summary.json").exists()
    assert len((tmp_path / "r1" / "usage.jsonl").read_text().splitlines()) == 22


def test_replayed_records_match_fixtures(tmp_path):
    _run(_ctx(tmp_path))
    out = orchestrator.VerifiedPaper(**json.loads((tmp_path / "r1" / "verify" / "sample_1.json").read_text()))
    expected = next(r for r in fixtures.records() if r.paper_id == "sample:1")
    provenance = {"model", "prompt_version", "schema_version", "grounded_pct", "dropped_ungrounded"}
    assert out.record.model_dump(exclude=provenance) == expected.model_dump(exclude=provenance)
    assert out.record.grounded_pct == 100.0


def test_resume_skips_finished_work(tmp_path):
    _run(_ctx(tmp_path))
    provider = _replay()
    s = _run(_ctx(tmp_path, provider))
    assert provider.calls == 0
    assert s["stages"]["extract"]["cached"] == 4 and s["stages"]["compare"]["status"] == "cached"


def test_redo_also_redoes_later_stages(tmp_path):
    _run(_ctx(tmp_path))
    provider = _replay()
    s = _run(_ctx(tmp_path, provider, redo={"extract"}))
    # 4 text + 4 architecture attempts (no replay answer) + 4 verifier + 1 limitation grouping + 4 cards + 4 judge;
    # facets and baseline stay cached
    assert provider.calls == 21 and s["stages"]["baseline"]["status"] == "cached"
    assert s["stages"]["parse"]["cached"] == 4 and s["stages"]["facets"]["cached"] == 4
    assert s["stages"]["verify"]["done"] == 4 and s["stages"]["compare"]["status"] == "ok"


def test_one_failing_paper_does_not_stop_the_run(tmp_path):
    provider = _replay(fail_on={"sample:2"})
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


# ---------- model tiers ----------
from app.config import MODEL_TIERS


def test_tiers_use_haiku_for_dev_and_sonnet_for_final():
    assert set(MODEL_TIERS["dev"].values()) <= {"claude-haiku-5-5", "claude-sonnet-5-5"}
    assert MODEL_TIERS["dev"]["extract"] == "claude-haiku-5-5"
    assert MODEL_TIERS["final"]["extract"] == MODEL_TIERS["final"]["synthesize"] == "claude-sonnet-5-5"
    for tier in MODEL_TIERS.values():
        assert tier["judge"] != tier["synthesize"]          # the judge never grades its own model
    assert MODEL_TIERS["final"]["verify"] != MODEL_TIERS["final"]["extract"]


class _Tagged(ReplayProvider):
    def __init__(self, tag):
        super().__init__(fixtures.records())
        self.model = tag


def test_metered_routes_each_stage_to_its_role(tmp_path):
    providers = {r: _Tagged(r) for r in ("extract", "verify", "schema", "synthesize", "judge")}
    ctx = _ctx(tmp_path, providers=providers)
    assert ctx.metered("extract_arch", "p").inner.model == "extract"
    assert ctx.metered("judge").inner.model == "judge"
    assert ctx.metered("schema").inner.model == "schema"


def test_reusing_a_run_folder_with_another_tier_is_refused(tmp_path, capsys):
    assert orchestrator.main(["--fixtures", "--runs-dir", str(tmp_path), "--run-id", "x"]) == 0
    assert orchestrator.main(["--fixtures", "--runs-dir", str(tmp_path), "--run-id", "x", "--tier", "final"]) == 2
    assert "Use a new --run-id" in capsys.readouterr().out
    assert orchestrator.main(["--fixtures", "--runs-dir", str(tmp_path), "--run-id", "x", "--tier", "final",
                              "--redo", "schema"]) == 0
    assert json.loads((tmp_path / "x" / "run.json").read_text())["tier"] == "final"


def test_default_run_id_names_the_tier(tmp_path, capsys):
    assert orchestrator.main(["--fixtures", "--runs-dir", str(tmp_path), "--tier", "final"]) == 0
    assert [p.name.split("-")[0] for p in tmp_path.iterdir()] == ["final"]
    assert "Tier: final" in capsys.readouterr().out


def test_redo_facets_only_reruns_facets_and_later(tmp_path):
    _run(_ctx(tmp_path))
    provider = _replay()
    s = _run(_ctx(tmp_path, provider, redo={"facets"}))
    assert provider.calls == 13                         # 4 facets + 1 limitation grouping + 4 gap cards + 4 judge
    assert s["stages"]["extract"]["cached"] == 4 and s["stages"]["facets"]["done"] == 4
    assert orchestrator.expand_redo({"schema"}) >= {"facets", "extract"}


def test_facets_saved_per_paper(tmp_path):
    _run(_ctx(tmp_path))
    from app.facet_extract import PaperFacets
    pf = PaperFacets(**json.loads((tmp_path / "r1" / "facets" / "sample_4.json").read_text()))
    assert [i.value for i in pf.facets["technique_family"]] == ["eviction", "quantization"]
    assert pf.facets["max_context_tested"][0].value == "32768"


def test_gap_check_labels_cells_and_gap_cards_use_them(tmp_path):
    queries = []
    def no_hits(query):                       # a search that answers but finds nothing
        queries.append(query)
        return []
    s = _run(_ctx(tmp_path, search=True, searches=[no_hits], topic="KV cache"))
    assert s["stages"]["gap_check"]["status"] == "ok" and queries and all("KV cache" in q for q in queries)
    data = json.loads((tmp_path / "r1" / "gap_check.json").read_text())["output"]
    assert {c["status"] for c in data if not c["paper_ids"]} == {"confirmed_empty"}
    cards = json.loads((tmp_path / "r1" / "synthesize.json").read_text())["output"]
    structural = [c for c in cards if c["gap_type"] == "structural"]
    assert structural and all(c["verification"] == "confirmed_empty" for c in structural)


def test_unify_spellings_across_papers():
    from app.schemas import Evidence, Item, PaperRecord
    it = lambda v: Item(value=v, evidence=Evidence(quote=f"uses {v}", section="experiments"))
    recs = [PaperRecord(paper_id="a", datasets=[it("GSM8K"), it("gsm8k")]),
            PaperRecord(paper_id="b", datasets=[it("GSM8K")]), PaperRecord(paper_id="c", datasets=[it("GSM8k")])]
    out = orchestrator.unify_spellings(recs)
    assert [[d.value for d in r.datasets] for r in out] == [["GSM8K"], ["GSM8K"], ["GSM8K"]]
    assert recs[2].datasets[0].value == "GSM8k"                      # input records untouched


def test_unify_spellings_merges_bracketed_and_suffixed_method_names():
    from app.schemas import Evidence, Item, PaperRecord
    it = lambda v: Item(value=v, evidence=Evidence(quote=f"uses {v}", section="method"))
    recs = [PaperRecord(paper_id="a", methods=[it("Lookahead"), it("Speculative decoding (SD)")]),
            PaperRecord(paper_id="b", methods=[it("LOOKAHEAD DECODING"), it("Speculative Decoding")]),
            PaperRecord(paper_id="c", methods=[it("Lookahead (Lade)"), it("LOOKAHEAD DECODING")])]
    out = orchestrator.unify_spellings(recs)
    names = {m.value for r in out for m in r.methods}
    assert names == {"Lookahead", "Speculative Decoding"} or names == {"Lookahead", "Speculative decoding (SD)"}
    assert [len(r.methods) for r in out] == [2, 2, 1]                 # c's two spellings became one
    assert orchestrator.spelling_key("Greedy", "datasets") == "greedy"
    assert orchestrator.spelling_key("SnapKV Decoding", "datasets") == "snapkvdecoding"   # suffix rule: methods only
