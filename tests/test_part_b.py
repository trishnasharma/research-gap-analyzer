"""Part B tests. Offline: synthetic data, MockProvider / fake Anthropic client. No network, no keys."""
import types

import anthropic
import pytest

from app import fixtures
from app.analyze import coverage
from app.extract import arch_pass, text_pass
from app.extract.quote_check import check_record, is_grounded
from app.providers import MockProvider, register_price
from app.providers.anthropic_provider import AnthropicProvider
from app.schemas import (SCHEMA_VERSION, ArchitectureExtraction, BaseModelConfig, CellStatus, Evidence, Item,
                         KVMethodProfile, KVPlugin, PaperExtraction, ParsedPaper)
from app.synthesize import baseline_single_prompt, gap_cards

TEXT = ("We propose SinkKV. We evaluate on LongBench with Llama-2-7B at 32k tokens. "
        "A limitation is that we only test decoder-only models.")


def item(value, quote, section="experiments"):
    return Item(value=value, evidence=Evidence(quote=quote, section=section))


def paper(pid="p:1", text=TEXT):
    return ParsedPaper(paper_id=pid, sections={"experiments": text})


# ---- schema / fixtures ----
def test_schema_version_and_fixtures_have_kv():
    assert SCHEMA_VERSION == "1.1"          # 1.0 = B kv profile; 1.1 = topic facets + Item.confidence
    assert all(r.kv for r in fixtures.records())
    assert all(g.base_model and g.kv_plugin for g in fixtures.arch_graphs())


# ---- quote check ----
def test_short_exact_quote_is_grounded():
    assert is_grounded("32k", "Llama-2-7B at 32k tokens")
    assert not is_grounded("32k", "Llama-2-7B at 4k tokens")


def test_ellipsis_quote_needs_every_segment():
    assert is_grounded("We propose SinkKV ... only test decoder-only models", TEXT)
    assert not is_grounded("We propose SinkKV ... and also evaluate on RULER benchmark", TEXT)


def test_check_record_drops_ungrounded_and_counts():
    rec = PaperExtraction(
        methods=[item("SinkKV", "We propose SinkKV.")],
        datasets=[item("LongBench", "We evaluate on LongBench with Llama-2-7B"), item("Ghost", "Invented sentence here")],
        kv=KVMethodProfile(base_models=[item("Llama-2-7B", "Llama-2-7B at 32k tokens")]))
    out, stats = check_record(rec, TEXT)
    assert [d.value for d in out.datasets] == ["LongBench"]
    assert stats == {"total": 4, "kept": 3, "dropped": 1, "grounded_pct": 75.0}
    assert out.kv.base_models


# ---- text pass ----
def test_text_pass_saves_record_with_provenance(tmp_path):
    ext = PaperExtraction(methods=[item("SinkKV", "We propose SinkKV.")], datasets=[item("Ghost", "not in paper")])
    rec = text_pass.run(paper(), MockProvider(lambda s, u, sch: ext), out_dir=tmp_path)
    assert [m.value for m in rec.methods] == ["SinkKV"] and rec.datasets == []
    assert rec.model == "mock-model" and rec.prompt_version and rec.schema_version == SCHEMA_VERSION
    assert rec.grounded_pct == 50.0 and rec.dropped_ungrounded == 1
    assert text_pass.load_records(tmp_path)[0].paper_id == "p:1"


def test_text_pass_retries_then_gives_up(tmp_path):
    n = {"c": 0}

    def bad(s, u, sch):
        n["c"] += 1
        return {"methods": "not a list"}  # fails validation inside MockProvider
    with pytest.raises(RuntimeError):
        text_pass.run(paper(), MockProvider(bad), out_dir=tmp_path, max_attempts=2)
    assert n["c"] == 2


def test_text_pass_marks_abstract_only_in_prompt(tmp_path):
    prov = MockProvider(lambda s, u, sch: PaperExtraction())
    rec = text_pass.run(paper(), prov, abstract_only=True, out_dir=tmp_path)
    assert rec.abstract_only and "only the abstract is available" in prov.calls[0]["user"]


# ---- provider ----
def test_anthropic_provider_cost_retry_and_effort_fallback(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    calls = []

    class Msgs:
        def create(self, **kw):
            calls.append(kw)
            assert "extra_body" not in kw          # extra_body output_config would drop the schema
            assert kw["output_config"]["format"]["type"] == "json_schema"
            if "effort" in kw["output_config"]:
                assert kw["output_config"]["effort"] == "low"
                raise anthropic.BadRequestError("no effort", response=types.SimpleNamespace(
                    status_code=400, headers={}, request=None), body=None)
            return types.SimpleNamespace(stop_reason="end_turn", stop_details=None,
                                         content=[types.SimpleNamespace(type="text", text=PaperExtraction().model_dump_json())],
                                         usage=types.SimpleNamespace(input_tokens=1000, output_tokens=500))
    p = AnthropicProvider("test-model")
    p.client = types.SimpleNamespace(messages=Msgs())
    register_price("test-model", 3.0, 15.0)
    out, res = p.extract("s", "u", PaperExtraction, effort="low", images=[b"png"])
    assert isinstance(out, PaperExtraction) and res.cost_usd == pytest.approx(0.0105)
    assert len(calls) == 2 and "effort" not in calls[-1]["output_config"]      # retried without effort, schema kept
    assert calls[-1]["messages"][0]["content"][0]["type"] == "image"
    with pytest.raises(ValueError):
        p.extract("s", "u", PaperExtraction, effort="max")


def test_json_format_makes_every_field_required():
    """The API rejects schemas with many optional fields ("Schema is too complex"); the provider sends a copy
    where every property is required (empty ones are nullable or lists)."""
    from app.providers.anthropic_provider import json_format

    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)
    schema = json_format(PaperExtraction)["schema"]
    objs = list(objects(schema))
    assert objs and all(set(o["required"]) == set(o["properties"]) for o in objs)
    assert "kv" in schema["required"]


# ---- coverage ----
def _recs():
    def r(pid, methods, datasets, ctx, base):
        return text_pass.PaperRecord(
            paper_id=pid, methods=[item(m, f"{m} quote") for m in methods],
            datasets=[item(d, f"{d} quote") for d in datasets],
            kv=KVMethodProfile(max_context_tested=ctx, base_models=[item(base, f"{base} quote")]))
    return [r("a", ["H2O"], ["LongBench"], 32768, "Llama-2-7B"), r("b", ["H2O"], ["PG-19"], 32768, "Llama-2-7B"),
            r("c", ["SnapKV"], ["LongBench"], 131072, "Mistral-7B"), r("d", ["SnapKV"], ["PG-19"], 131072, "Mistral-7B")]


def test_build_keeps_ui_contract_and_flags_empty():
    cells = {(c.method, c.dataset): c for c in coverage.build(fixtures.records())}
    assert cells[("StreamingLLM", "Needle-in-a-Haystack")].status == CellStatus.unverified_empty


def test_synonyms_merge_rows():
    recs = _recs()
    recs[2].methods[0].value = "snap-kv"
    canon = lambda n: "SnapKV" if n.lower() == "snap-kv" else n
    by = {(c.method, c.dataset): c for c in coverage.build(recs, canon)}
    assert by[("SnapKV", "LongBench")].paper_ids == ["c"] and ("snap-kv", "LongBench") not in by


def test_extra_matrices_and_buckets():
    m = coverage.build_all(_recs())
    ctx = {(c.method, c.dataset): c.paper_ids for c in m["technique_x_context"]}
    assert ctx[("H2O", "16k-64k")] == ["a", "b"] and ctx[("H2O", "64k-256k")] == []
    base = {(c.method, c.dataset): c.paper_ids for c in m["technique_x_base_model"]}
    assert base[("SnapKV", "Mistral-7B")] == ["c", "d"] and base[("SnapKV", "Llama-2-7B")] == []
    assert coverage.bucket_context(4096) == "<=4k" and coverage.bucket_context(1_000_000) == ">256k"


def test_meaningful_empty_cells_ignore_single_paper_rows():
    recs = _recs() + [text_pass.PaperRecord(paper_id="z", methods=[item("Lone", "Lone quote")],
                                           datasets=[item("PG-19", "PG-19 quote")])]
    empties = coverage.meaningful_empty_cells(coverage.build(recs))
    assert not any(c.method == "Lone" for c in empties)


# ---- architecture / KV memory ----
def _graph(reported, budget="20%"):
    base = BaseModelConfig(name="Llama-2-7B", n_layers=32, n_heads=32, n_kv_heads=32, head_dim=128)
    return arch_pass.ArchitectureGraph(paper_id="p", base_model=base, kv_plugin=KVPlugin(family="eviction", budget=budget),
                                       reported_kv_memory_gb=reported)


def test_kv_bytes_llama2_7b_32k():
    assert arch_pass.kv_bytes(_graph(None).base_model, 32768) / 1e9 == pytest.approx(17.18, abs=0.01)


def test_kv_memory_check_statuses():
    assert arch_pass.kv_memory_check(_graph(3.4), 32768)["status"] == "ok"
    bad = arch_pass.kv_memory_check(_graph(10.0), 32768)
    assert bad["status"] == "mismatch" and bad["rel_error"] > 0.3
    assert arch_pass.kv_memory_check(_graph(None), 32768)["status"] == "skipped"
    assert arch_pass.kv_memory_check(_graph(3.4, budget="adaptive"), 32768)["status"] == "skipped"
    assert arch_pass.fraction_kept(KVPlugin(budget="4-bit"), 1000) == 0.25
    assert arch_pass.fraction_kept(KVPlugin(budget="512 tokens"), 1024) == 0.5


def test_fixture_graphs_pass_memory_check():
    for g in fixtures.arch_graphs():
        assert arch_pass.kv_memory_check(g, g.base_model.max_context)["status"] == "ok"


def test_arch_pass_run_fills_check_and_passes_figure(tmp_path):
    ext = arch_pass.ArchitectureAnswer(
        base_model=arch_pass.BaseModelMention(name="Llama-2-7B", n_layers=32, max_context=32768),
        kv_plugin=KVPlugin(family="eviction", budget="20%"), reported_kv_memory_gb=3.4)
    prov = MockProvider(lambda s, u, sch: ext)
    g = arch_pass.run(ParsedPaper(paper_id="p:1", sections={"method": "m", "experiments": "e"}), prov,
                      figure_png=b"png", out_dir=tmp_path)        # default lookup: evals/hf_configs.json
    assert g.base_model.n_heads == 32 and g.base_model.head_dim == 128
    assert g.kv_memory_check["status"] == "ok" and prov.calls[0]["images"] == [b"png"]
    assert list(tmp_path.glob("*.json"))
    p = {x.key: x.value for x in g.nodes[-1].params}
    assert p["model"] == "Llama-2-7B" and p["stated_in_paper"] == "max_context,n_layers"
    assert p["config_source"] == "reference:Llama-2-7B" and "n_heads" in p["from_config"]


def test_base_model_numbers_from_paper_win_and_missing_config_gives_none():
    mention = arch_pass.BaseModelMention(name="Some-LLM", n_layers=40)
    ref = ("huggingface:org/some-llm", {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "hidden_size": 4096,
                                        "head_dim": None, "max_context": 8192})
    base, prov = arch_pass.complete_base_model(mention, lambda n, r: ref)
    assert base.n_layers == 40 and base.n_kv_heads == 8 and base.head_dim == 128
    assert prov["stated_in_paper"] == ["n_layers"] and prov["config_source"] == "huggingface:org/some-llm"
    base, prov = arch_pass.complete_base_model(mention, lambda n, r: None)
    assert base is None and "n_heads" in prov["missing"]


# ---- baseline ----
def test_baseline_returns_claims_and_saves(tmp_path):
    out = baseline_single_prompt.BaselineGaps(gaps=[baseline_single_prompt.BaselineGap(claim="g1", why="w")])
    claims = baseline_single_prompt.run(["T\nA"], MockProvider(lambda s, u, sch: out), out_path=tmp_path / "b.json")
    assert claims == ["g1"] and (tmp_path / "b.json").exists()


# ---- gap cards ----
def _by_schema(draft):
    """Mock answer per requested schema: no limitation groups, the given draft for gap cards."""
    return lambda s, u, sch: gap_cards.LimitationGroups(groups=[]) if sch is gap_cards.LimitationGroups else draft


def _draft(idx=(0,), claim="Untested combination."):
    return _by_schema(gap_cards.GapDraft(claim=claim, feasibility="easy", evidence_idx=list(idx)))


def test_cards_cite_only_real_quotes_and_use_rule_confidence():
    recs, cells = fixtures.records(), coverage.build(fixtures.records())
    real = {e.quote for r in recs for e in
            [i.evidence for i in r.methods + r.datasets + r.limitations + (r.kv.base_models if r.kv else [])]}
    cards = gap_cards.generate(recs, cells, MockProvider(_draft((0, 1, 99))))
    assert cards
    for c in cards:
        assert c.evidence and all(e.quote in real for e in c.evidence)
        assert 0 <= c.confidence <= 1 and c.model == "mock-model"


def test_cards_refused_without_claim_or_citation():
    recs, cells = fixtures.records(), coverage.build(fixtures.records())
    assert gap_cards.generate(recs, cells, MockProvider(_by_schema(gap_cards.GapDraft(claim=None)))) == []
    assert gap_cards.generate(recs, cells, MockProvider(_draft(()))) == []


def test_verified_gaps_score_higher_and_non_gaps_are_skipped():
    assert gap_cards.rule_confidence(2, "confirmed_empty") > gap_cards.rule_confidence(2, "unverified")
    cells = coverage.build(_recs())
    for c in cells:
        if (c.method, c.dataset) == ("H2O", "PG-19"):
            c.paper_ids, c.status = [], CellStatus.retrieval_miss
    cands = gap_cards.candidates_from_cells(cells, _recs())
    assert not any(("H2O", "PG-19") in c["cells"] for c in cands)


def test_limitation_clusters_need_two_papers():
    recs = fixtures.records()
    assert len(gap_cards.candidates_from_limitations(recs[:1])) == 0


def test_sdk_keeps_schema_when_effort_is_set():
    """Through the real SDK: effort and the JSON schema both reach the API in output_config."""
    import httpx2 as httpx
    sent = {}

    def handler(request):
        import json as _json
        sent.update(_json.loads(request.content))
        return httpx.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "test-model", "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [{"type": "text", "text": PaperExtraction().model_dump_json()}]})
    p = AnthropicProvider("test-model")
    p.client = anthropic.Anthropic(api_key="x", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    out, _ = p.extract("s", "u", PaperExtraction, effort="low")
    assert isinstance(out, PaperExtraction)
    assert sent["output_config"]["effort"] == "low"
    assert sent["output_config"]["format"]["type"] == "json_schema"


def test_cell_candidates_rank_popular_pairs_first_and_spread_rows():
    recs = _recs() + [text_pass.PaperRecord(paper_id=p, methods=[item("H2O", "H2O quote")],
                                           datasets=[item("RULER", "RULER quote")]) for p in ("e", "f")]
    cells = coverage.build(recs)
    papers = lambda key, val: len({p for c in cells if getattr(c, key) == val for p in c.paper_ids})
    cands = gap_cards.candidates_from_cells(cells, recs, per_row=1)
    scores = [papers("method", m) * papers("dataset", d) for m, d in (c["cells"][0] for c in cands)]
    assert cands and scores == sorted(scores, reverse=True)                     # most-used pairs first
    assert len({c["cells"][0][0] for c in cands}) == len(cands)                # at most one per method
    assert "papers use it" in cands[0]["hint"]


def test_limitations_grouped_by_meaning_need_two_papers():
    recs = fixtures.records()[:2]
    items = [(r.paper_id, i) for r in recs for i in r.limitations + r.future_work]
    assert len({p for p, _ in items}) == 2
    first_other = next(n for n, (p, _) in enumerate(items) if p != items[0][0])
    groups = gap_cards.LimitationGroups(groups=[
        gap_cards.LimitationGroup(label="short contexts only", item_ids=[0, first_other, 999]),
        gap_cards.LimitationGroup(label="one paper only", item_ids=[0])])
    cands = gap_cards.candidates_from_limitations_llm(recs, MockProvider(lambda s, u, sch: groups))
    assert len(cands) == 1 and cands[0]["type"] == "stated" and len(cands[0]["evidence"]) == 2


def test_generate_mixes_candidate_kinds():
    recs, cells = fixtures.records(), coverage.build(fixtures.records())
    seen = []

    def answer(s, u, sch):
        if sch is gap_cards.LimitationGroups:
            items = [(r.paper_id, i) for r in recs for i in r.limitations + r.future_work]
            other = next(n for n, (p, _) in enumerate(items) if p != items[0][0])
            return gap_cards.LimitationGroups(groups=[gap_cards.LimitationGroup(label="x", item_ids=[0, other])])
        seen.append(u.split(":")[0])
        return gap_cards.GapDraft(claim="c", feasibility="f", evidence_idx=[0])
    gap_cards.generate(recs, cells, MockProvider(answer), max_cards=2)
    assert seen[:2] == ["Candidate (structural)", "Candidate (stated)"]
