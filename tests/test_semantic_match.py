"""Paraphrase-aware matching, offline: the model is a stub."""
from app.providers.base import LLMResult
from app.schemas import ArchitectureGraph, ArchNode, ArchParam, BaseModelConfig, PaperRecord
from evals import metrics
from evals.run_folder_eval import base_model_accuracy, base_model_identification, same_model
from evals.semantic_match import Pair, Pairs, SemanticMatcher, clean, values_for

EV = {"quote": "q", "section": "results"}
GOLD = {"paper_id": "p", "results": [{"value": "with a 20% budget, accuracy comparable to the full KV cache", "evidence": EV},
                                     {"value": "up to 29x higher throughput", "evidence": EV}]}
PRED = PaperRecord(paper_id="p", results=[
    {"value": "H2O with less than 20% KV cache budget achieves comparable performance as full KV embeddings", "evidence": EV},
    {"value": "a claim not in the answer key", "evidence": EV}])


class Stub:
    model = "stub"

    def __init__(self, pairs):
        self.pairs, self.calls = pairs, 0

    def extract(self, system, user, schema, **kw):
        self.calls += 1
        out = Pairs(pairs=self.pairs)
        return out, LLMResult(output=out.model_dump(), input_tokens=1, output_tokens=1, latency_ms=0,
                              model="stub", cost_usd=0.001)


def test_strict_wording_misses_the_paraphrase():
    assert metrics.field_prf(PRED, GOLD)["results"] == metrics.Counts(tp=0, fp=2, fn=2)


def test_paraphrase_pairs_count_and_are_cached(tmp_path):
    stub = Stub([Pair(field="results", gold=0, pred=0)])
    m = SemanticMatcher(stub, tmp_path)
    sem = m.match(values_for(PRED), values_for(GOLD))
    assert metrics.field_prf(PRED, GOLD, semantic=sem)["results"] == metrics.Counts(tp=1, fp=1, fn=1)
    again = SemanticMatcher(None, tmp_path).match(values_for(PRED), values_for(GOLD))   # no model: cache
    assert again == sem and stub.calls == 1 and m.cost_usd == 0.001


def test_bad_indices_and_reuse_are_dropped():
    pred, gold = {"results": ["a", "b"]}, {"results": ["x"]}
    pairs = [Pair(field="results", gold=0, pred=0), Pair(field="results", gold=0, pred=1),
             Pair(field="results", gold=5, pred=0), Pair(field="methods", gold=0, pred=0)]
    assert clean(pairs, pred, gold) == {"results": [(0, 0)]}


def test_no_model_no_cache_changes_nothing(tmp_path):
    assert SemanticMatcher(None, tmp_path).match(values_for(PRED), values_for(GOLD)) == {}


def _graph(pid, name, stated, n_kv=32):
    base = BaseModelConfig(name=name, n_layers=32, n_heads=32, n_kv_heads=n_kv, head_dim=128, hidden_size=4096)
    node = ArchNode(id="base_model", type="embedding", params=[
        ArchParam(key="model", value=name), ArchParam(key="config_source", value="huggingface:x/y"),
        ArchParam(key="stated_in_paper", value=stated), ArchParam(key="from_config", value="-")])
    return ArchitectureGraph(paper_id=pid, base_model=base, nodes=[node])


def test_only_numbers_stated_in_the_paper_are_checked_against_hf():
    import json
    configs = json.loads(open("evals/hf_configs.json").read())
    r = base_model_accuracy([_graph("a", "Llama-2-7B", "n_layers"), _graph("b", "Llama-2-7B", "-", n_kv=8)], configs)
    assert r["checked"] == 1 and r["accuracy"] == 1.0          # b's wrong n_kv_heads came from HF, not counted


def test_base_model_identification_against_golden():
    golden = {"a": {"architecture": {"nodes": [{"id": "e", "type": "embedding",
                                                "params": [{"key": "model", "value": "Mistral-7B-Instruct"}]}]}}}
    r = base_model_identification([_graph("a", "Mistral-7B-Instruct-v0.2", "-"), _graph("z", "OPT-6.7B", "-")], golden)
    assert (r["identified"], r["judged"], r["complete"], r["graphs"]) == (1, 1, 2, 2)
    assert same_model("llama-2-7b-hf", "Llama-2-7B") and not same_model("Llama-2-7B", "Llama-2-13B")
