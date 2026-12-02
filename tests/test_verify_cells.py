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
