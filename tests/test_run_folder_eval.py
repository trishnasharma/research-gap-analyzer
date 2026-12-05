import asyncio
import json

from app import fixtures, orchestrator
from app.schemas import ArchitectureGraph, BaseModelConfig
from evals.run_folder_eval import base_model_accuracy, evaluate_run, find_config
from tests.test_orchestrator import _ctx
from ui.run_data import load_run


def test_evals_json_fills_dashboard_results(tmp_path):
    asyncio.run(orchestrator.run(_ctx(tmp_path, run_id="r1"), orchestrator.fixture_papers()))
    golden = tmp_path / "golden"
    golden.mkdir()
    rec = next(r for r in fixtures.records() if r.paper_id == "sample:1").model_dump(mode="json")
    rec["datasets"].append({"value": "RULER", "evidence": {"quote": "", "section": "experiments"}})   # one miss
    (golden / "sample_1.json").write_text(json.dumps(rec))
    r = evaluate_run(tmp_path / "r1", golden)
    rows = {x["metric"].split(" (")[0]: x for x in r["results"]}
    assert r["detail"]["f1_with_verifier"]["papers"] == 1
    assert 0 < r["detail"]["f1_with_verifier"]["datasets"] < 1
    assert rows["Gap cards: judge supported / partly / unsupported"]["ours"] == "4 / 0 / 0"
    assert rows["Gaps produced"]["baseline"] == "2"
    assert load_run(tmp_path / "r1").results == r["results"]          # the dashboard reads the same rows


def test_base_model_accuracy():
    configs = json.loads(open("evals/hf_configs.json").read())
    assert find_config("llama-2-7b-hf", configs)[0] == "Llama-2-7B"
    good = BaseModelConfig(name="Llama-2-7B", n_layers=32, n_heads=32, n_kv_heads=32, head_dim=128, hidden_size=4096)
    bad = good.model_copy(update={"name": "Mistral-7B-Instruct", "n_kv_heads": 32})
    graphs = [ArchitectureGraph(paper_id="a", base_model=good), ArchitectureGraph(paper_id="b", base_model=bad),
              ArchitectureGraph(paper_id="c", base_model=good.model_copy(update={"name": "Falcon-40B"}))]
    r = base_model_accuracy(graphs, configs)
    assert r["checked"] == 8 and r["no_config"] == [{"paper_id": "c", "model": "Falcon-40B"}]
    assert any("n_kv_heads" in m for p in r["per_paper"] for m in p["mismatches"])
