import asyncio
import json

from app import orchestrator
from app.schemas import CoverageCell
from tests.test_orchestrator import _ctx
from ui.run_data import evidence_for, list_runs, load_demo, load_run, matrix_title, total_cost
from ui.views.overview import order_columns, top_cols, top_rows, with_total


def test_dummy_data_loads_and_says_so():
    d = load_demo()
    assert d.is_dummy and "Dummy" in d.label
    assert {"technique_x_context", "technique_x_dataset"} <= set(d.matrices)
    assert d.cards and all(r["gap_id"] for r in d.judge_report)
    assert all("dummy" in r["ours"] for r in d.results)          # no dummy number passes as a result
    assert d.kpis["cost_usd"] == total_cost(d.run_log) and "human_steps" not in d.kpis


def test_run_folder_loads(tmp_path):
    ctx = _ctx(tmp_path, run_id="r1")
    asyncio.run(orchestrator.run(ctx, orchestrator.fixture_papers()))
    assert list_runs(tmp_path) == [tmp_path / "r1"]
    d = load_run(tmp_path / "r1")
    assert not d.is_dummy and d.kpis["papers"] == 4 and d.kpis["gap_cards"] == len(d.cards) == 4
    assert len(d.records) == 4 and "technique_x_dataset" in d.matrices
    assert d.judge_report and d.baseline
    log = {r["stage"]: r for r in d.run_log}
    assert log["gap_check"]["status"] == "skipped" and log["extract"]["detail"] == "done 4"
    quotes = evidence_for(d.records, "sample:1", "H2O", "LongBench")
    assert [q[0] for q in quotes] == ["H2O", "LongBench"]


def test_labels_and_column_order():
    assert matrix_title("technique_x_base_model") == "Technique × base model"
    assert order_columns(["16k-64k", "4k-16k", "<=4k"]) == ["<=4k", "4k-16k", "16k-64k"]
    assert order_columns(["PG-19", "LongBench"]) == ["PG-19", "LongBench"]


def test_run_cost_is_the_run_log_total(tmp_path):
    ctx = _ctx(tmp_path, run_id="r1")
    asyncio.run(orchestrator.run(ctx, orchestrator.fixture_papers()))
    run = tmp_path / "r1"
    with open(run / "usage.jsonl", "a", encoding="utf-8") as f:      # an earlier invocation + an eval call
        f.write(json.dumps({"stage": "extract", "cost_usd": 0.25}) + "\n")
        f.write(json.dumps({"stage": "semantic_eval", "cost_usd": 0.05}) + "\n")
    d = load_run(run)
    log = {r["stage"]: r for r in d.run_log}
    assert log["other"]["detail"] == "semantic_eval"
    assert d.kpis["cost_usd"] == total_cost(d.run_log) >= 0.30
    table = with_total(d.run_log)
    assert table.iloc[-1]["stage"] == "total" and table.iloc[-1]["cost_usd"] == d.kpis["cost_usd"]


def test_top_rows_keeps_the_most_used_methods():
    cells = [CoverageCell(method=m, dataset=ds, paper_ids=ids, status="covered")
             for m, ds, ids in [("A", "x", ["p1"]), ("B", "x", ["p1", "p2"]), ("B", "y", ["p3"]),
                                ("C", "y", ["p1", "p2"])]]
    assert top_rows(cells, limit=2) == ["B", "C"]
    assert top_rows(cells) == ["B", "C", "A"]
    assert top_cols(cells, limit=1) == ["y"] and top_cols(cells) == ["y", "x"]     # y: 3 papers, x: 2



def test_grounding_percent_keeps_one_decimal():
    from ui.views.overview import pct
    assert (pct(99.5), pct(100.0), pct(None)) == ("99.5%", "100%", "—")


def test_verdict_counts_marks_unjudged_cards():
    from ui.views.gap_cards import verdict_counts
    d = load_demo()
    judge = {r["gap_id"]: r for r in d.judge_report}
    counts = verdict_counts(d.cards, judge)
    assert sum(counts.values()) == len(d.cards)
    assert verdict_counts(d.cards, {}) == {"not judged": len(d.cards)}


def test_architecture_dropdown_uses_technique_names():
    from app.schemas import ArchitectureGraph, ArchNode, ArchParam
    from ui.views.architecture import dropdown_labels, short_name
    emb = lambda m: ArchNode(id="e", type="embedding", params=[ArchParam(key="model", value=m)])
    gs = [ArchitectureGraph(paper_id=f"arxiv:{i}", nodes=[emb("Llama-2-7B")]) for i in ("1", "2", "3")]
    labels = dropdown_labels(gs, {"arxiv:1": "H2O", "arxiv:2": "KIVI", "arxiv:3": "KIVI"})
    assert list(labels) == ["H2O · Llama-2-7B", "KIVI · Llama-2-7B (2)", "KIVI · Llama-2-7B (3)"]
    assert list(dropdown_labels(gs[:1])) == ["arxiv:1 · Llama-2-7B"]               # no record: paper id
    assert short_name("DySpec: dynamic token tree construction") == "DySpec"
    assert short_name("ZSMerge (head-level budget allocation, residual merging, compensated scoring)") == "ZSMerge"
    assert short_name("Big Little Decoder (BiLD)") == "Big Little Decoder (BiLD)"


def test_llama_1_names_find_the_stored_llama_7b_config():
    from app.extract.hf_config import key, lookup
    assert key("Llama 1-7B") == key("LLaMA-1 7B") == key("LLaMA-7B")
    assert key("LLaMA 13B") == key("LLaMA-13B") != key("LLaMA-3B")         # the 13 is not a version
    assert key("Llama-2-7b-hf") == key("Llama-2-7B")
    assert lookup("Llama 1-7B")[0] == "reference:LLaMA-7B"


def test_3d_message_says_why_a_model_cannot_be_drawn():
    from app.schemas import ArchitectureGraph, ArchNode, ArchParam
    from ui.views.architecture import why_not_3d, with_config
    emb = lambda m: ArchNode(id="base_model", type="embedding", params=[ArchParam(key="model", value=m)])
    fastgen = with_config(ArchitectureGraph(paper_id="arxiv:2310.01801", nodes=[emb("Llama 1-7B")]))
    assert fastgen.base_model and fastgen.base_model.n_layers == 32 and why_not_3d(fastgen) is None
    palm = ArchitectureGraph(paper_id="arxiv:2310.15141", nodes=[emb("PaLM-2-Bison")])
    msg = why_not_3d(with_config(palm), {"arxiv:2310.15141": "SpecTr"})
    assert "SpecTr" in msg and "PaLM-2-Bison" in msg and "no layer or head numbers" in msg
    none = ArchitectureGraph(paper_id="arxiv:1", nodes=[emb("unspecified")])
    assert "doesn't name one base model" in why_not_3d(with_config(none))


def test_memory_estimate_uses_the_base_model_config():
    from app.schemas import ArchitectureGraph, BaseModelConfig, KVPlugin
    from ui import arch_viz
    g = ArchitectureGraph(paper_id="arxiv:1", kv_plugin=KVPlugin(budget="20% of tokens"),
                          base_model=BaseModelConfig(name="Llama-2-7B", n_layers=32, n_heads=32, n_kv_heads=32, head_dim=128))
    full = arch_viz.base_kv_bytes(g, 4096)
    assert full == 2 * 32 * 32 * 128 * 4096 * 2                        # K and V, fp16: 2 GiB
    assert arch_viz.compressed_kv_bytes(g, 4096) == full * 0.2
