from pathlib import Path

import httpx
import pymupdf

from app.ingest import run, semantic_scholar
from app.schemas import PaperMeta


def test_read_seed_ids(tmp_path):
    seeds = tmp_path / "seed_ids.txt"
    seeds.write_text("# survey refs\narxiv:2401.00001  # first\n\n2401.00002\narxiv:2401.00001\n", encoding="utf-8")
    assert run.read_seed_ids(seeds) == ["arxiv:2401.00001", "2401.00002"]


def test_parse_one_uses_abstract_when_there_is_no_pdf(tmp_path):
    meta = PaperMeta(paper_id="s2:x", title="T", abstract="Only the abstract.", abstract_only=True)
    parsed, how = run.parse_one(meta, tmp_path)
    assert parsed.sections == {"abstract": "Only the abstract."} and parsed.figure_paths == []
    assert how == "abstract"


def _pdf(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    rows = [("1 Introduction", True), ("Caches are large.", False), ("2 SampleEvict", True),
            ("We evict tokens.", False), ("3 Experiments", True), ("We test on SampleBench.", False)]
    for i, (text, heading) in enumerate(rows):
        page.insert_text((72, 72 + 18 * i), text, fontname="hebo" if heading else "helv", fontsize=12 if heading else 10)
    doc.save(path)
    doc.close()


def test_parse_one_falls_back_to_the_pdf_parser_when_grobid_is_down(tmp_path, monkeypatch):
    pdf = tmp_path / "abc.pdf"
    _pdf(pdf)

    def refuse(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(run.grobid_client, "parse_pdf", refuse)
    meta = PaperMeta(paper_id="arxiv:2401.00001", title="T", abstract="From the metadata.", pdf_path=str(pdf))
    parsed, how = run.parse_one(meta, tmp_path, "grobid")
    assert how.startswith("pdf_text (grobid failed: ConnectError)")
    assert list(parsed.sections) == ["abstract", "introduction", "method", "experiments"]
    assert parsed.sections["abstract"] == "From the metadata."  # the PDF had no abstract heading
    assert parsed.figure_paths and Path(parsed.figure_paths[0]).exists()


def test_fetch_metadata_falls_back_to_arxiv_when_semantic_scholar_refuses(tmp_path, monkeypatch):
    def too_many(*args, **kwargs):
        raise semantic_scholar.SemanticScholarError("POST /paper/batch still failing after 6 attempts")

    monkeypatch.setattr(run.semantic_scholar, "fetch_batch_raw", too_many)
    monkeypatch.setattr(run.arxiv, "fetch_meta", lambda ids, raw_dir=None: [
        PaperMeta(paper_id="arxiv:2401.00001", title="A", arxiv_id="2401.00001")])
    metas, unknown, note = run.fetch_metadata(["arxiv:2401.00001v2", "arxiv:2401.00009"], tmp_path)
    assert [m.paper_id for m in metas] == ["arxiv:2401.00001"]
    assert unknown == ["arxiv:2401.00009"] and "Semantic Scholar unavailable" in note


def test_fetch_metadata_fills_what_semantic_scholar_lacks_from_arxiv(tmp_path, monkeypatch):
    raw = {"paperId": "abc", "title": "From S2", "externalIds": {"ArXiv": "2401.00001"}}
    monkeypatch.setattr(run.semantic_scholar, "fetch_batch_raw", lambda ids, raw_dir=None: [raw, None, raw])
    asked = []

    def from_arxiv(ids, raw_dir=None):
        asked.extend(ids)
        return [PaperMeta(paper_id="arxiv:2401.00002", title="From arXiv", arxiv_id="2401.00002")]

    monkeypatch.setattr(run.arxiv, "fetch_meta", from_arxiv)
    metas, unknown, note = run.fetch_metadata(["2401.00001", "2401.00002", "arxiv:2401.00001v2"], tmp_path)
    assert [m.title for m in metas] == ["From S2", "From arXiv"]  # the v2 duplicate is dropped
    assert asked == ["2401.00002"] and unknown == [] and note == ""
