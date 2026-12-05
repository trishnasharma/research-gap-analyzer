import json

import pytest

from app import fixtures
from app.schemas import ArchitectureGraph, PaperRecord
from evals import metrics, run_eval

H2O = "arxiv:2306.14048"


def _item(value, section="experiments"):
    return {"value": value, "evidence": {"quote": f"We use {value}.", "section": section}}


def _record(**fields):
    data = {"paper_id": "p1"}
    for k, values in fields.items():
        data[k] = _item(values) if k == "research_question" else [_item(v) for v in values]
    return PaperRecord(**data)


def test_normalize_case_punctuation_and_aliases():
    assert metrics.normalize("  Llama-2-7B ") == "llama 2 7b"
    assert metrics.normalize("CNN/DailyMail") == metrics.normalize("CNN / Daily Mail") == "cnn daily mail"
    assert metrics.normalize("Heavy-Hitter Oracle") == "h2o"
    assert metrics.normalize("2.5%") == "2.5%"


def test_exact_matching_counts():
    pred = _record(datasets=["LongBench", "PG-19", "MMLU"])
    gold = _record(datasets=["longbench", "PG19", "Needle-in-a-Haystack"])
    c = metrics.field_prf(pred, gold, fuzzy=False)["datasets"]
    assert (c.tp, c.fp, c.fn) == (1, 2, 2)      # "PG-19" vs "PG19" differs without fuzzy matching
    assert c.precision == pytest.approx(1 / 3) and c.recall == pytest.approx(1 / 3)


def test_fuzzy_matching_is_one_to_one():
    pairs, fp, fn = metrics.match_values(["PG-19", "PG19 test"], ["PG19"], fuzzy=True)
    assert len(pairs) == 1 and len(fp) == 1 and fn == []
    assert pairs[0] == ("pg 19", "pg19")


def test_longbench_v2_is_not_longbench_under_exact_match():
    pairs, _, _ = metrics.match_values(["LongBench v2"], ["LongBench"], fuzzy=False)
    assert pairs == []


def test_auto_mode_uses_fuzzy_only_for_free_text():
    pred = _record(datasets=["PG-19"], limitations=["only tested up to 32K tokens"])
    gold = _record(datasets=["PG19"], limitations=["experiments only tested up to 32K tokens"])
    counts = metrics.field_prf(pred, gold)
    assert counts["datasets"].tp == 0
    assert counts["limitations"].tp == 1


def test_empty_fields_score_perfect_and_f1_math():
    counts = metrics.field_prf(_record(), _record())
    assert counts["future_work"].f1 == 1.0
    c = metrics.Counts(tp=2, fp=1, fn=1)
    assert c.f1 == pytest.approx(2 / 3)
    assert metrics.Counts(fp=3).precision == 0.0


def test_aggregate_micro_average():
    a = {f: metrics.Counts() for f in metrics.FIELDS}
    a["methods"] = metrics.Counts(1, 0, 1)
    b = {f: metrics.Counts() for f in metrics.FIELDS}
    b["methods"] = metrics.Counts(1, 1, 0)
    total = metrics.aggregate([a, b])
    assert total["methods"] == metrics.Counts(2, 1, 1)
    assert total["ALL"] == metrics.Counts(2, 1, 1)


def test_needs_review_items_can_be_skipped():
    # Own example, not the live golden file (whose flags change as people review it).
    ev = {"quote": "", "section": "experiments"}
    gold = {"paper_id": H2O, "datasets": [{"value": "XSUM", "evidence": ev},
                                          {"value": "ROUGE-only", "evidence": ev, "needs_review": True}]}
    pred = PaperRecord(paper_id=H2O)
    assert metrics.field_prf(pred, gold)["datasets"].fn == 2
    assert metrics.field_prf(pred, gold, skip_needs_review=True)["datasets"].fn == 1


def test_golden_files_load_and_have_architecture():
    golden = run_eval.load_golden()
    assert H2O in golden
    g = golden[H2O]
    assert ArchitectureGraph(**g["architecture"]).num_layers == 32
    for field in metrics.LIST_FIELDS:
        for item in g[field]:
            assert item["evidence"]["section"]
            assert item["evidence"]["quote"] or item.get("needs_review"), (field, item["value"])


def test_arch_accuracy_vs_hf_configs():
    configs = fixtures.hf_configs()
    result = metrics.arch_accuracy_all(fixtures.arch_graphs_kv(), configs)
    assert result["accuracy"] == 1.0 and result["no_config"] == []
    g = fixtures.arch_graphs_kv()[0].model_copy(deep=True)
    g.num_layers = 40
    acc, rows = metrics.arch_accuracy(g, configs["LLaMA-7B"])
    assert acc == 0.75 and [r["setting"] for r in rows if not r["match"]] == ["num_hidden_layers"]


def test_run_eval_end_to_end(tmp_path, capsys):
    gold = run_eval.load_golden()[H2O]
    perfect = PaperRecord(**gold).model_dump()
    noisy = dict(perfect, datasets=perfect["datasets"][:4] + [_item("MMLU")])
    (tmp_path / "a.json").write_text(json.dumps([noisy]), encoding="utf-8")

    counts, missing = run_eval.evaluate(run_eval.load_predictions(tmp_path), {H2O: gold})
    assert missing == []
    assert counts["methods"].f1 == 1.0
    assert counts["datasets"] == metrics.Counts(tp=4, fp=1, fn=4)

    assert run_eval.main(["--pred", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "datasets" in out and "F1" in out and "need_review" in out


def test_run_eval_default_checks_fixture_architectures(capsys):
    assert run_eval.main([]) == 0
    assert "100% of checked numbers match" in capsys.readouterr().out


def test_check_quotes_against_parsed_text(tmp_path):
    import json
    from evals.run_eval import check_quotes
    (tmp_path / "arxiv_1.json").write_text(json.dumps(
        {"paper_id": "arxiv:1", "sections": {"experiments": "We report results on LongBench."}}))
    gold = {"paper_id": "arxiv:1", "datasets": [
        {"value": "LongBench", "evidence": {"quote": "We report results on LongBench.", "section": "experiments"}},
        {"value": "PG-19", "evidence": {"quote": "We report results on PG-19.", "section": "Empirical Evaluation"}},
        {"value": "COPA", "evidence": {"quote": "", "section": "experiments"}, "needs_review": True}]}
    problems = check_quotes(gold, tmp_path)
    assert problems == ["datasets 'PG-19': section 'Empirical Evaluation' is not a canonical name",
                        "datasets 'PG-19': quote not found in the paper text"]
    assert "quotes not checked" in check_quotes({"paper_id": "arxiv:2"}, tmp_path)[0]


def test_placeholders_are_not_scored():
    labeled = run_eval.load_golden()
    everything = run_eval.load_golden(include_placeholders=True)
    assert H2O in labeled and len(everything) == 8
    assert all(not run_eval.is_placeholder(g) for g in labeled.values())
    assert all(g["_meta"]["assigned_to"] == "Person A" for g in everything.values() if run_eval.is_placeholder(g))


def test_only_reviewed_golden_files_count():
    assert run_eval.is_placeholder({"_meta": {"status": "placeholder"}})
    assert run_eval.is_placeholder({"_meta": {"status": "draft"}})       # AI-assisted drafts need a person first
    assert not run_eval.is_placeholder({"_meta": {"status": "reviewed"}})
    assert not run_eval.is_placeholder({"paper_id": "x"})                # no _meta: older format
