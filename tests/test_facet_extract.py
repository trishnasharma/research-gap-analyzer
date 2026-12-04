from app import fixtures
from app.facet_extract import (FacetExtraction, PaperFacets, build_prompt, check, coverage_by_facet,
                               extract_facets, facet_matrix, paper_text, parse_number)
from app.providers.replay_provider import ReplayProvider
from app.schema_agent import ProposedSchema, TopicSchema
from app.schemas import ParsedPaper

SCHEMA = TopicSchema(topic="KV cache compression", facets=ProposedSchema(**fixtures.topic_schema_kv()).facets,
                     n_papers=4)
PAPER = ParsedPaper(paper_id="p1", sections={
    "abstract": "We propose a heavy-hitter eviction policy for the KV cache.",
    "experiments": "We test on sequences of up to 32K tokens. Results on LongBench follow.",
    "related_work": "Prior work quantizes the cache.",
})


def _item(value, quote, section="experiments"):
    return {"value": value, "evidence": {"quote": quote, "section": section}}


def _answer(**facets):
    return FacetExtraction(facets=[{"name": n, "items": items} for n, items in facets.items()])


def test_parse_number():
    assert parse_number("32768") == "32768"
    assert parse_number("32K tokens", "tokens") == "32768"
    assert parse_number("32k", None) == "32000"
    assert parse_number("1.5M", "params") == "1500000"
    assert parse_number("about 4,096", "tokens") == "4096"
    assert parse_number("not reported") is None


def test_check_keeps_supported_values_and_explains_drops():
    answer = _answer(
        technique_family=[_item("Eviction", "We propose a heavy-hitter eviction policy for the KV cache.",
                                "method"),                                      # case + wrong section
                          _item("pruning", "We propose a heavy-hitter eviction policy for the KV cache."),
                          _item("quantization", "We quantize everything to 2 bits.")],  # not in the text
        max_context_tested=[_item("32K", "We test on sequences of up to 32K tokens."),
                            _item("64K", "We test on sequences of up to 32K tokens.")],  # single-valued
        training_free=[_item("yes", "")],
        made_up_facet=[_item("x", "Results on LongBench follow.")],
    )
    pf = check(answer, SCHEMA, PAPER)
    fam = pf.facets["technique_family"]
    assert [i.value for i in fam] == ["eviction"] and fam[0].evidence.section == "abstract"
    assert pf.facets["max_context_tested"][0].value == "32768"
    assert pf.facets["training_free"] == [] and pf.facets["granularity"] == []
    reasons = {(d["facet"], d["reason"]) for d in pf.dropped}
    assert reasons == {("technique_family", "not an allowed value"),
                       ("technique_family", "quote not found in paper"),
                       ("max_context_tested", "single-valued facet already has a value"),
                       ("training_free", "no quote"),
                       ("made_up_facet", "facet not in the schema")}


def test_prompt_lists_facets_and_skips_related_work():
    prompt = build_prompt(SCHEMA, PAPER)
    assert "allowed values: eviction, sliding_window_sink, quantization" in prompt
    assert "max_context_tested [number (tokens), single value]" in prompt
    assert "Paper id: p1\n" in prompt and "## experiments" in prompt
    assert "Prior work quantizes" not in prompt
    long = ParsedPaper(paper_id="p2", sections={"method": "x" * 50_000, "results": "y" * 50_000})
    assert len(paper_text(long)) < 41_000


def test_extract_facets_with_replay_and_matrix():
    provider = ReplayProvider([], canned={"FacetExtraction": fixtures.paper_facets_kv()})
    from app.orchestrator import fixture_papers
    papers = fixture_papers()
    out = [extract_facets(papers[pid], SCHEMA, provider) for pid in sorted(papers)]
    assert provider.calls == 4 and all(not p.dropped for p in out)

    m = facet_matrix(out, "technique_family", "inference_phase", SCHEMA)
    assert m[("eviction", "decode")] == ["sample:1", "sample:4"]
    assert m[("quantization", "prefill")] == ["sample:3"]
    assert m[("eviction", "prefill")] == []                  # never studied: a candidate gap
    assert len(m) == 3 * 2
    assert coverage_by_facet(out)["granularity"] == 1.0


def test_empty_schema_makes_no_call():
    provider = ReplayProvider([])
    pf = extract_facets(PAPER, TopicSchema(topic="t", facets=[], n_papers=0), provider)
    assert provider.calls == 0 and pf == PaperFacets(paper_id="p1")
