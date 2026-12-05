import json

import pytest

from app import fixtures
from app.providers.replay_provider import ReplayProvider
from app.schema_agent import (FacetSpec, FacetValue, ProposedSchema, build_prompt, consensus,
                              propose_schema, same_facet, validate)
from evals import schema_eval

IDS = {"sample:1", "sample:2", "sample:3", "sample:4"}
ABSTRACTS = {pid: f"Abstract of {pid}." for pid in IDS}


def _facet(name, values=None, ids=("sample:1", "sample:2"), vtype="category"):
    values = values if values is not None else {"a": ["sample:1"], "b": ["sample:2"]}
    return FacetSpec(name=name, description=f"{name} facet", value_type=vtype, paper_ids=list(ids),
                     allowed_values=[FacetValue(value=v, paper_ids=p) for v, p in values.items()])


def _replay(answer=None):
    return ReplayProvider([], canned={"ProposedSchema": answer or fixtures.topic_schema_kv()})


def test_fixture_schema_loads_and_passes_validation():
    proposed = ProposedSchema(**fixtures.topic_schema_kv())
    kept, notes = validate(proposed.facets, IDS)
    assert len(kept) == len(proposed.facets) and notes == []


def test_validate_drops_reserved_unknown_ids_and_thin_facets():
    facets = [
        _facet("Datasets"),                                                   # reserved field
        _facet("Technique Family", {"eviction": ["sample:1", "arxiv:9999"], "quant": ["sample:3"],
                                    "ghost": ["arxiv:0000"]}),               # unknown ids + empty value
        _facet("only_one_value", {"x": ["sample:1", "sample:2"]}),          # can't split the set
        _facet("context_length", {}, ids=["sample:1"], vtype="number"),     # one supporting paper
        _facet("technique_family"),                                           # duplicate after renaming
    ]
    kept, notes = validate(facets, IDS)
    assert [f.name for f in kept] == ["technique_family"]
    assert [v.value for v in kept[0].allowed_values] == ["eviction", "quant"]
    assert kept[0].allowed_values[0].paper_ids == ["sample:1"]
    joined = " | ".join(notes)
    for expected in ("repeats a fixed PaperRecord field", "unknown paper ids", "'ghost' (no supporting paper)",
                     "fewer than 2 supported values", "fewer than 2 supporting papers", "duplicate"):
        assert expected in joined


def test_same_facet_matches_on_names_or_values():
    assert same_facet(_facet("technique_family"), _facet("compression_technique_family"))
    assert same_facet(_facet("approach", {"eviction": ["sample:1"], "quantization": ["sample:2"]}),
                      _facet("method_kind", {"eviction": ["sample:1"], "quantization": ["sample:3"]}))
    assert not same_facet(_facet("granularity", {"token": ["sample:1"], "head": ["sample:2"]}),
                          _facet("inference_phase", {"prefill": ["sample:1"], "decode": ["sample:2"]}))


def test_consensus_keeps_majority_facets():
    a, b, c = _facet("technique_family"), _facet("granularity", {"t": ["sample:1"], "h": ["sample:2"]}), \
        _facet("odd_one", {"p": ["sample:1"], "q": ["sample:2"]})
    kept, notes = consensus([[a, b], [a, b, c], [a]])
    assert [f.name for f in kept] == ["technique_family", "granularity"]
    assert any("odd_one" in n and "1 of 3" in n for n in notes)


def test_propose_schema_with_samples_and_prompt():
    provider = _replay()
    schema = propose_schema("KV cache compression", ABSTRACTS, provider, samples=3)
    assert provider.calls == 3 and schema.samples == 3 and schema.n_papers == 4
    assert "technique_family" in [f.name for f in schema.facets]
    prompt = build_prompt("KV cache compression", {"p1": "x " * 2000})
    assert "[p1]" in prompt and len(prompt) < 1700        # abstracts are capped


def test_propose_schema_needs_abstracts():
    with pytest.raises(ValueError):
        propose_schema("t", {}, _replay())


def test_schema_recall_against_hand_written_kv_fields(tmp_path, capsys):
    schema = propose_schema("KV cache compression", ABSTRACTS, _replay())
    reference = json.loads(schema_eval.REFERENCE.read_text(encoding="utf-8"))
    r = schema_eval.schema_recall(schema, reference)
    assert r["matched"]["technique_family"] == "technique_family"
    assert r["matched"]["phase"] == "inference_phase"
    assert set(r["missed"]) == {"compression_ratio", "base_models"}
    assert r["recall"] == pytest.approx(5 / 7)

    path = tmp_path / "schema.json"
    path.write_text(json.dumps({"output": schema.model_dump()}), encoding="utf-8")
    assert schema_eval.main([str(path)]) == 0
    assert "5/7" in capsys.readouterr().out


def test_ids_without_source_prefix_are_resolved():
    from app.schema_agent import resolve_ids
    ids = {"arxiv:2306.14048", "arxiv:2309.17453", "doi:10.1/x"}
    assert resolve_ids(["2306.14048", "arxiv:2309.17453", "[2309.17453]", "10.1/x", "9999.0"], ids) == \
        ["arxiv:2306.14048", "arxiv:2309.17453", "arxiv:2309.17453", "doi:10.1/x", "9999.0"]
