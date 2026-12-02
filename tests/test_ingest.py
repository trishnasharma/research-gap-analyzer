import json

import httpx
import pytest

from app.ingest import arxiv, semantic_scholar as s2
from app.schemas import PaperMeta

RAW = {
    "paperId": "abc",
    "title": "Synthetic paper",
    "year": 2024,
    "venue": "",
    "abstract": "Placeholder.",
    "externalIds": {"ArXiv": "2401.00001"},
    "citationCount": 3,
}


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_id_conversion():
    assert s2.to_s2_id("arxiv:2306.14048") == "ARXIV:2306.14048"
    assert s2.to_s2_id("2306.14048v2") == "ARXIV:2306.14048"  # S2 wants no version
    assert s2.to_s2_id("arxiv:2306.14048v3") == "ARXIV:2306.14048"
    assert s2.to_s2_id("s2:abc") == "abc"
    assert s2.to_s2_id("DOI:10.1/x") == "DOI:10.1/x"


def test_to_meta_prefers_arxiv_id():
    meta = s2.to_meta(RAW)
    assert (meta.paper_id, meta.arxiv_id, meta.s2_id, meta.venue) == ("arxiv:2401.00001", "2401.00001", "abc", None)
    assert s2.to_meta({"paperId": "zzz", "title": "No arXiv"}).paper_id == "s2:zzz"


def test_fetch_batch_retries_skips_unknown_ids_and_caches(tmp_path):
    calls, sleeps = [], []

    def handler(request):
        calls.append(json.loads(request.content)["ids"])
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json=[RAW, None])

    kw = dict(client=_client(handler), raw_dir=tmp_path, sleep=sleeps.append)
    metas = s2.fetch_batch(["arxiv:2401.00001", "arxiv:9999.99999"], **kw)
    assert [m.paper_id for m in metas] == ["arxiv:2401.00001"]
    assert calls == [["ARXIV:2401.00001", "ARXIV:9999.99999"]] * 2
    assert sleeps == [2.0]
    # the raw response is on disk, so a second call makes no request
    assert s2.fetch_batch(["arxiv:2401.00001", "arxiv:9999.99999"], **kw) == metas
    assert len(calls) == 2
    assert s2.fetch_batch_raw(["arxiv:2401.00001", "arxiv:9999.99999"], **kw)[0]["citationCount"] == 3


def test_fetch_batch_chunks_at_500(tmp_path):
    sizes = []

    def handler(request):
        ids = json.loads(request.content)["ids"]
        sizes.append(len(ids))
        return httpx.Response(200, json=[None] * len(ids))

    ids = [f"arxiv:2401.{i:05d}" for i in range(501)]
    assert s2.fetch_batch(ids, client=_client(handler), raw_dir=tmp_path, sleep=lambda _: None) == []
    assert sizes == [500, 1]


def test_fetch_batch_gives_up_after_repeated_429(tmp_path):
    client = _client(lambda request: httpx.Response(429))
    with pytest.raises(s2.SemanticScholarError):
        s2.fetch_batch(["arxiv:2401.00001"], client=client, raw_dir=tmp_path, sleep=lambda _: None)


def test_search_pages_until_limit(tmp_path):
    offsets = []

    def handler(request):
        offset = int(request.url.params["offset"])
        offsets.append((offset, request.url.params["limit"], request.url.params.get("year")))
        page = [{"paperId": f"p{offset + i}", "title": "T"} for i in range(100)]
        return httpx.Response(200, json={"total": 1000, "offset": offset, "next": offset + 100, "data": page})

    metas = s2.search("kv cache", 150, year="2023-2026", client=_client(handler), raw_dir=tmp_path, sleep=lambda _: None)
    assert len(metas) == 150 and metas[-1].paper_id == "s2:p149"
    assert offsets == [(0, "100", "2023-2026"), (100, "50", "2023-2026")]


def test_download_pdf_is_hash_named_rate_limited_and_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "_last_call", 0.0)
    calls, sleeps = [], []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, content=b"%PDF-1.5 " + request.url.path.encode())

    kw = dict(client=_client(handler), sleep=sleeps.append)
    first = arxiv.download_pdf("2401.00001", tmp_path, **kw)
    second = arxiv.download_pdf("2401.00002", tmp_path, **kw)
    assert first.name != second.name and len(first.stem) == 64
    assert arxiv.pdf_hash(first) == first.stem
    assert len(sleeps) == 1 and 2.5 < sleeps[0] <= 3.0
    assert arxiv.download_pdf("2401.00001", tmp_path, **kw) == first
    assert calls == ["/pdf/2401.00001", "/pdf/2401.00002"]


def test_download_all_marks_abstract_only(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "_last_call", 0.0)

    def handler(request):
        if request.url.path.endswith("2401.00001"):
            return httpx.Response(200, content=b"%PDF-1.5 x")
        return httpx.Response(200, content=b"<html>No PDF for this submission</html>")

    metas = [
        PaperMeta(paper_id="arxiv:2401.00001", title="a", arxiv_id="2401.00001"),
        PaperMeta(paper_id="arxiv:2401.00002", title="b", arxiv_id="2401.00002"),
        PaperMeta(paper_id="s2:zzz", title="c"),
    ]
    out = arxiv.download_all(metas, tmp_path, client=_client(handler), sleep=lambda _: None)
    assert [m.abstract_only for m in out] == [False, True, True]
    assert out[0].pdf_path.endswith(".pdf") and out[1].pdf_path is None


# Shape copied from a real export.arxiv.org response (2026-12-02); abstracts shortened.
ATOM = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <id>https://arxiv.org/api/x</id>
  <title>arXiv Query: search_query=&amp;id_list=2306.14048,2407.08454</title>
  <entry>
    <id>http://arxiv.org/abs/2407.08454v2</id>
    <title>Model Tells You Where to Merge: Adaptive KV Cache Merging
  for LLMs on Long-Context Tasks</title>
    <summary>How to efficiently serve Large Language Models (LLMs) has become a pressing issue.</summary>
    <published>2024-07-11T12:50:42Z</published>
    <arxiv:primary_category term="cs.CL"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2306.14048v3</id>
    <title>H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models</title>
    <summary>Placeholder summary.</summary>
    <published>2023-06-24T20:11:14Z</published>
    <arxiv:journal_ref>NeurIPS 2023</arxiv:journal_ref>
  </entry>
</feed>"""


def test_fetch_meta_from_arxiv_keeps_seed_order_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "_last_call", 0.0)
    calls = []

    def handler(request):
        calls.append(request.url.params["id_list"])
        return httpx.Response(200, text=ATOM)

    kw = dict(client=_client(handler), raw_dir=tmp_path, sleep=lambda _: None)
    metas = arxiv.fetch_meta(["arxiv:2306.14048v3", "2407.08454", "2401.99999"], **kw)
    assert [m.paper_id for m in metas] == ["arxiv:2306.14048", "arxiv:2407.08454"]  # asked order, unknown id dropped
    assert (metas[0].year, metas[0].venue, metas[0].title[:8]) == (2023, "NeurIPS 2023", "H$_2$O: ")
    assert metas[1].title == "Model Tells You Where to Merge: Adaptive KV Cache Merging for LLMs on Long-Context Tasks"
    assert arxiv.fetch_meta(["arxiv:2306.14048v3", "2407.08454", "2401.99999"], **kw) == metas
    assert calls == ["2306.14048,2407.08454,2401.99999"]


def test_download_retries_then_reports_the_failure_without_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "_last_call", 0.0)
    attempts = {"2401.00001": 0, "2401.00002": 0}

    def handler(request):
        aid = request.url.path.rsplit("/", 1)[-1]
        attempts[aid] += 1
        if aid == "2401.00001" and attempts[aid] < 3:
            return httpx.Response(503)  # recovers on the third try
        if aid == "2401.00002":
            return httpx.Response(429)  # never recovers
        return httpx.Response(200, content=b"%PDF-1.5 ok")

    metas = [PaperMeta(paper_id=f"arxiv:{a}", title="t", arxiv_id=a) for a in attempts]
    failures = {}
    out = arxiv.download_all(metas, tmp_path, client=_client(handler), sleep=lambda _: None, failures=failures)
    assert [m.abstract_only for m in out] == [False, True]
    assert attempts == {"2401.00001": 3, "2401.00002": 3}
    assert list(failures) == ["arxiv:2401.00002"] and "429" in failures["arxiv:2401.00002"]
