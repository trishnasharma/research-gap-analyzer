from app.judge import agreement, judge_all
from app.providers.base import MockProvider
from app.schemas import Evidence, EvidenceRef, GapCard, Item, ParsedPaper, PaperRecord
from app.verify_llm import build_prompt, check_datasets
from app import orchestrator

PAPER = ParsedPaper(paper_id="p1", sections={
    "related_work": "Prior methods were evaluated on PG-19.",
    "experiments": "We report results on LongBench. We also run Needle-in-a-Haystack.",
})


def _item(v, q, sec="experiments"):
    return Item(value=v, evidence=Evidence(quote=q, section=sec))


RECORD = PaperRecord(paper_id="p1", datasets=[
    _item("LongBench", "We report results on LongBench."),
    _item("PG-19", "Prior methods were evaluated on PG-19.", "related_work"),
    _item("Needle-in-a-Haystack", "We also run Needle-in-a-Haystack."),
])


def test_second_opinion_drops_cited_only_and_flags_unclear():
    answer = {"verdicts": [{"index": 0, "verdict": "used"},
                           {"index": 1, "verdict": "cited_only", "reason": "related work"},
                           {"index": 2, "verdict": "unclear"}, {"index": 9, "verdict": "used"}]}
    provider = MockProvider(lambda *_: answer)
    record, dropped, flags = check_datasets(PAPER, RECORD, provider)
    assert [d.value for d in record.datasets] == ["LongBench", "Needle-in-a-Haystack"]
    assert dropped[0]["value"] == "PG-19" and "cited_only (related work)" in dropped[0]["reason"]
    assert [f["value"] for f in flags] == ["Needle-in-a-Haystack"]
    assert [d.confidence for d in record.datasets] == ["high", "low"]
    assert provider.calls[0]["effort"] == "low"
    prompt = build_prompt(PAPER, RECORD.datasets)
    assert "[1] PG-19 (section related_work)" in prompt and "## experiments" in prompt


def test_second_opinion_skips_papers_without_datasets():
    provider = MockProvider(lambda *_: {"verdicts": []})
    record, dropped, flags = check_datasets(PAPER, PaperRecord(paper_id="p1"), provider)
    assert provider.calls == [] and dropped == flags == []


def test_verify_stage_keeps_paper_when_second_opinion_fails(tmp_path):
    def boom(*_):
        raise RuntimeError("API down")
    ctx = orchestrator.RunContext(run_dir=tmp_path, provider=MockProvider(boom),
                                  usage=orchestrator.UsageLog(tmp_path / "u.jsonl"))
    v = orchestrator.stage_verify(ctx, PAPER, orchestrator.ExtractedPaper(record=RECORD), "p1")
    assert len(v.record.datasets) == 3 and "second-opinion check failed" in v.notes[-1]


def _card(gid, quotes, conf=0.6):
    return GapCard(gap_id=gid, claim=f"claim {gid}", gap_type="structural", confidence=conf,
                   evidence=[EvidenceRef(paper_id="p1", quote=q) for q in quotes])


def test_judge_policy_and_quote_check():
    verdicts = {"claim g1": "supported", "claim g2": "partly", "claim g3": "unsupported"}
    provider = MockProvider(lambda _s, user, _schema: {"verdict": next(v for k, v in verdicts.items() if k in user),
                                                      "reason": "r"})
    cards = [_card("g1", ["We report results on LongBench."]),
             _card("g2", ["We report results on LongBench.", "A sentence nobody wrote."]),
             _card("g3", ["We also run Needle-in-a-Haystack."]),
             _card("g4", ["Invented quote."])]
    kept, report = judge_all(cards, provider, {"p1": PAPER})
    assert [c.gap_id for c in kept] == ["g1", "g2"]
    g2 = kept[1]
    assert g2.confidence == 0.3 and g2.verification.endswith("+judge:partly") and len(g2.evidence) == 1
    rows = {r["gap_id"]: r for r in report}
    assert rows["g2"]["quotes_removed"] == 1
    assert rows["g4"]["reason"] == "no cited quote found in its paper"
    assert len(provider.calls) == 3                       # g4 dropped without a call


def test_judge_human_agreement():
    report = [{"gap_id": "a", "verdict": "supported"}, {"gap_id": "b", "verdict": "partly"},
              {"gap_id": "c", "verdict": "supported"}, {"gap_id": "d", "verdict": "unsupported"}]
    r = agreement(report, {"a": "supported", "b": "supported", "c": "supported", "d": "unsupported"})
    assert r["n"] == 4 and r["accuracy"] == 0.75 and 0 < r["kappa"] < 1
    assert agreement(report, {})["n"] == 0


def test_expand_redo_follows_dependencies():
    assert orchestrator.expand_redo({"extract"}) == {"extract", "verify", "normalize", "compare",
                                                      "gap_check", "synthesize", "judge"}
    assert orchestrator.expand_redo({"judge"}) == {"judge"}
    assert "baseline" in orchestrator.expand_redo({"schema"}) and "facets" in orchestrator.expand_redo({"schema"})
