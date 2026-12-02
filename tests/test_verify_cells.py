import csv
import json
from datetime import date

import httpx

from app.analyze import verify_cells as vc
from app.ingest import openalex
from app.schemas import CellStatus, CoverageCell

CUTOFF = date(2024, 6, 30)
ALIASES = {"SampleEvict": ["SampleEvict", "Sample Evict"], "SampleBench": ["SampleBench", "SB"]}


def cell(status=CellStatus.unverified_empty):
    return CoverageCell(method="SampleEvict", dataset="SampleBench", status=status)


def paper(title, abstract="", published=None, arxiv_id=None, pid="p1"):
    return {"source": "test", "id": pid, "title": title, "abstract": abstract,
            "published": published, "url": None, "arxiv_id": arxiv_id}


def run(results, **kw):
    queries = []

    def search(query):
        queries.append(query)
        return results

    out, evidence = vc.verify_with_evidence(cell(), ALIASES, cutoff=CUTOFF, searches=[search], **kw)
    return out, evidence, queries


def test_mentions_is_whole_term_and_separator_tolerant():
    assert vc.mentions("We test sample-evict on it", ["Sample Evict"])
    assert vc.mentions("results on Needle in a Haystack.", ["Needle-in-a-Haystack"])
    assert not vc.mentions("the SampleEvictor baseline", ["SampleEvict"])
    assert not vc.mentions("evaluated on LongBench v2", ["LongBench"])
    assert not vc.mentions("evaluated on LongBench-v2", ["LongBench"])
    assert vc.mentions("evaluated on LongBench v2", ["LongBench v2"])


def test_mentions_reads_through_latex_and_subscripts():
    assert vc.mentions("H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference", ["H2O"])
    assert vc.mentions("we compare with H₂O and CaM, on LongBench", ["H2O"])
    assert vc.plain(r"$\\mathrm{H}_2\\mathrm{O}$ and KV$^2$") == "H2O and KV2"


def test_short_names_must_match_case_exactly():
    assert vc.mentions("including H2O and CaM, showing", ["CaM"])
    assert not vc.mentions("a camera (cam) module and Grad-CAM maps", ["CaM"])
    assert not vc.mentions("we shift into a higher gear with a ruler", ["GEAR", "RULER"])
    assert vc.mentions("results on RULER and longbench", ["RULER"]) and vc.mentions("results on longbench", ["LongBench"])


def test_is_after_handles_dates_and_bare_years():
    assert vc.is_after("2024-07-01", CUTOFF) and not vc.is_after("2024-06-30", CUTOFF)
    assert vc.is_after("2025", CUTOFF) and not vc.is_after("2024", CUTOFF)
    assert not vc.is_after(None, CUTOFF) and not vc.is_after("2030-01-01", None)


def test_confirmed_empty_needs_both_entities_in_one_paper():
    out, evidence, queries = run([
        paper("SampleEvict on other data", "nothing relevant", "2023-01-01"),
        paper("A SampleBench study", "no method here", "2023-01-01", pid="p2"),
    ])
    assert out.status == CellStatus.confirmed_empty and evidence.hits == []
    assert queries == ["SampleEvict SampleBench", "SampleEvict SB", "Sample Evict SampleBench", "Sample Evict SB"]
    assert evidence.queries == queries


def test_retrieval_miss_when_an_older_paper_covers_the_cell():
    out, evidence, _ = run([
        paper("Old paper", "SampleEvict evaluated on SampleBench.", "2023-05-01", arxiv_id="2305.00001v2"),
        paper("New paper", "Sample-Evict on SB.", "2025-01-01", pid="p2"),
    ], corpus_ids=["arxiv:2305.00001"])
    assert out.status == CellStatus.retrieval_miss
    assert [(h.title, h.after_cutoff, h.in_corpus) for h in evidence.hits] == [
        ("Old paper", False, True), ("New paper", True, False),
    ]
    assert evidence.hits[0].arxiv_id == "2305.00001"


def test_closed_later_when_every_hit_is_newer_than_the_cutoff():
    out, evidence, _ = run([paper("New", "SampleEvict on SampleBench", "2025-02-01")])
    assert out.status == CellStatus.closed_later and evidence.cutoff == "2024-06-30"


def test_same_paper_from_two_sources_is_one_hit_and_context_is_appended():
    a = paper("The Same Paper", "SampleEvict on SampleBench", "2023", pid="s2")
    b = paper("The same paper.", "SampleEvict on SampleBench", "2023-03-01", pid="oa")
    seen = []
    out, evidence = vc.verify_with_evidence(
        cell(), ALIASES, cutoff=CUTOFF, context="KV cache",
        searches=[lambda q: seen.append(q) or [a], lambda q: [b]],
    )
    assert len(evidence.hits) == 1 and seen[0] == "SampleEvict SampleBench KV cache"


def test_same_paper_is_one_hit_when_only_one_source_knows_its_arxiv_id():
    a = paper("Same Paper", "SampleEvict on SampleBench", "2023-03-01", arxiv_id="2303.00001", pid="s2")
    b = paper("Same paper", "SampleEvict on SampleBench", "2023-03-01", arxiv_id=None, pid="oa")
    c = paper("Renamed in the published version", "SampleEvict on SampleBench", "2023", arxiv_id="2303.00001v2", pid="oa2")
    _, evidence = vc.verify_with_evidence(cell(), ALIASES, cutoff=CUTOFF, searches=[lambda q: [a], lambda q: [b, c]])
    assert [h.id for h in evidence.hits] == ["s2"]


def test_in_corpus_is_also_found_by_title():
    hit = paper("Model Tells You: Where to Merge?", "SampleEvict on SampleBench", "2023-03-01")
    _, evidence = vc.verify_with_evidence(
        cell(), ALIASES, cutoff=CUTOFF, searches=[lambda q: [hit]], corpus_titles=["Model tells you where to merge"])
    assert evidence.hits[0].in_corpus


def test_cell_stays_unverified_when_every_search_fails():
    calls = []

    def down(query):
        calls.append(query)
        raise RuntimeError("429 Too Many Requests")

    out, evidence = vc.verify_with_evidence(cell(), ALIASES, cutoff=CUTOFF, searches=[down])
    assert out.status == CellStatus.unverified_empty  # not confirmed_empty: we could not look
    assert evidence.sources_ok == [] and evidence.errors == ["down: RuntimeError: 429 Too Many Requests"]
    assert len(calls) == 1  # a failing source is not asked the remaining queries


def test_one_source_failing_does_not_stop_the_other():
    def down(query):
        raise RuntimeError("no network")

    def up(query):
        return []

    out, evidence = vc.verify_with_evidence(cell(), ALIASES, cutoff=CUTOFF, searches=[down, up])
    assert out.status == CellStatus.confirmed_empty
    assert evidence.sources_ok == ["up"] and len(evidence.errors) == 1


def test_verify_all_retries_cells_that_could_not_be_checked(tmp_path):
    state = {"up": False}

    def search(query):
        if not state["up"]:
            raise RuntimeError("down")
        return []

    out_path = tmp_path / "v.json"
    first, _ = vc.verify_all([cell()], ALIASES, out_path=out_path, searches=[search])
    assert first[0].status == CellStatus.unverified_empty
    state["up"] = True
    second, evidence = vc.verify_all([cell()], ALIASES, out_path=out_path, searches=[search])
    assert second[0].status == CellStatus.confirmed_empty and len(evidence) == 1


def test_verify_all_drops_a_source_that_keeps_failing(tmp_path):
    calls = {"down": 0, "up": 0}

    def down(query):
        calls["down"] += 1
        raise RuntimeError("429")

    def up(query):
        calls["up"] += 1
        return []

    cells = [CoverageCell(method=f"M{i}", dataset="D", status=CellStatus.unverified_empty) for i in range(5)]
    labeled, evidence = vc.verify_all(cells, {}, out_path=None, searches=[down, up])
    assert all(c.status == CellStatus.confirmed_empty for c in labeled)
    assert calls == {"down": 2, "up": 5}  # asked once per cell, dropped after two failing cells
    assert [len(v.errors) for v in evidence] == [1, 1, 0, 0, 0]


def test_cells_from_records_normalizes_names_first(tmp_path):
    ev = {"quote": "q", "section": "experiments"}
    records = [
        {"paper_id": "p1", "methods": [{"value": "H2O (Heavy-Hitter Oracle)", "evidence": ev}],
         "datasets": [{"value": "NIAH", "evidence": ev}]},
        {"paper_id": "p2", "methods": [{"value": "Heavy Hitter Oracle", "evidence": ev}],
         "datasets": [{"value": "needle in a haystack", "evidence": ev}, {"value": "LongBench", "evidence": ev}]},
    ]
    path = tmp_path / "records.json"
    path.write_text(json.dumps(records))
    cells = vc.cells_from_records(path)
    assert {(c.method, c.dataset): c.paper_ids for c in cells} == {
        ("H2O", "LongBench"): ["p2"], ("H2O", "Needle-in-a-Haystack"): ["p1", "p2"],
    }


def test_covered_cells_are_left_alone():
    covered = cell(CellStatus.covered)
    assert vc.verify(covered, ALIASES, searches=[lambda q: 1 / 0]) is covered


def test_verify_all_writes_evidence_and_resumes(tmp_path):
    calls = []

    def search(query):
        calls.append(query)
        return []

    out_path = tmp_path / "verifications.json"
    cells = [cell(), cell(CellStatus.covered)]
    labeled, evidence = vc.verify_all(cells, ALIASES, out_path=out_path, searches=[search])
    assert [c.status for c in labeled] == [CellStatus.confirmed_empty, CellStatus.covered]
    assert json.loads(out_path.read_text())[0]["label"] == "confirmed_empty"
    n = len(calls)
    again, _ = vc.verify_all(cells, ALIASES, out_path=out_path, searches=[search])
    assert len(calls) == n and again == labeled


def test_review_sheet_and_precision(tmp_path):
    def v(label, i):
        return vc.Verification(method=f"m{i}", dataset="d", label=label)

    evidence = [v(CellStatus.confirmed_empty, i) for i in range(10)] + [v(CellStatus.retrieval_miss, 99)]
    sheet = tmp_path / "review.csv"
    assert vc.write_review_sheet(evidence, sheet, n=4) == 4
    with sheet.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert sorted(r["label"] for r in rows) == ["confirmed_empty"] * 3 + ["retrieval_miss"]  # rare label kept

    answers = iter(["y", "n", "y"])
    for r in rows:
        r["correct"] = "y" if r["label"] == "retrieval_miss" else next(answers)
    with sheet.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert vc.precision_per_label(sheet) == {
        "confirmed_empty": {"n": 3, "correct": 2, "precision": 0.667},
        "retrieval_miss": {"n": 1, "correct": 1, "precision": 1.0},
    }


def test_openalex_abstract_and_search(tmp_path):
    assert openalex.abstract_text({"cache": [1], "KV": [0], "compression": [2]}) == "KV cache compression"
    assert openalex.abstract_text(None) == ""
    calls = []

    def handler(request):
        calls.append(request.url.params["search"])
        return httpx.Response(200, json={"results": [{"id": "https://openalex.org/W1", "title": "T"}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    kw = dict(client=client, raw_dir=tmp_path, sleep=lambda _: None)
    assert openalex.search_raw("h2o longbench", **kw)[0]["title"] == "T"
    assert openalex.search_raw("h2o longbench", **kw)[0]["title"] == "T"
    assert calls == ["h2o longbench"]


def test_openalex_arxiv_id_from_a_real_shaped_work():
    # field layout copied from a real api.openalex.org response (2026-12-02)
    work = {"ids": {"openalex": "https://openalex.org/W4400611829", "doi": "https://doi.org/10.48550/arxiv.2407.08454",
                    "arxiv": "https://arxiv.org/abs/2407.08454"},
            "primary_location": {"landing_page_url": "http://arxiv.org/abs/2407.08454"}}
    assert openalex.arxiv_id(work) == "2407.08454"
    assert openalex.arxiv_id({"ids": {"doi": "https://doi.org/10.48550/arXiv.2306.14048"}}) == "2306.14048"
    assert openalex.arxiv_id({"primary_location": {"landing_page_url": "https://arxiv.org/abs/2306.14048v3"}}) == "2306.14048"
    assert openalex.arxiv_id({"ids": {"doi": "https://doi.org/10.1145/1234"}, "primary_location": None}) is None


def test_openalex_budget_error_is_raised_not_retried(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={"error": "daily budget used"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        openalex.search_raw("x", client=client, raw_dir=tmp_path, sleep=lambda _: None)
    except httpx.HTTPStatusError:
        pass
    else:
        raise AssertionError("expected the 429 to surface")
    assert len(calls) == 1
