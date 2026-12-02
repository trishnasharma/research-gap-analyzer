from pathlib import Path

import httpx
import pymupdf

from app.parse import figures, grobid_client
from app.schemas import PaperMeta

TEI_XML = (Path(__file__).parent / "samples" / "sample.tei.xml").read_text(encoding="utf-8")


def test_canonical_section_keywords():
    c = grobid_client.canonical_section
    assert c("Experimental Results") == "experiments"
    assert c("Limitations and Future Work") == "limitations"
    assert c("Conclusion and Future Work") == "conclusion"
    assert c("Preliminaries") == "related_work"
    assert c("SnapKV") is None


def test_tei_sections_are_canonical():
    s = grobid_client.tei_to_parsed("sample:tei", TEI_XML).sections
    assert list(s) == [
        "abstract", "introduction", "related_work", "method", "experiments",
        "limitations", "conclusion", "appendix",
    ]
    assert "placeholder text" in s["abstract"]
    assert "Long contexts make the cache large [1]." in s["introduction"]
    # a heading named after the method, its formula and its subsection all land in method
    assert "SampleEvict: Evicting Sample Tokens" in s["method"]
    assert "s = a + b" in s["method"]
    assert "stays inside the method section" in s["method"]
    # subsections follow their parent, except an explicit limitations heading
    assert "20% budget" in s["experiments"]
    assert "Attention mass is concentrated." in s["experiments"]
    assert s["limitations"].endswith("We did not test contexts beyond 32K tokens.")
    assert "Lettered section" in s["appendix"] and "More numbers in the annex." in s["appendix"]


def test_tei_drops_references_and_acknowledgements():
    parsed = grobid_client.tei_to_parsed("sample:tei", TEI_XML)
    everything = "\n".join(parsed.sections.values())
    assert "We thank nobody" not in everything
    assert "Some reference" not in everything
    assert "Overview of SampleEvict" not in everything  # figure captions are not section text


def test_tei_tables_as_text():
    tables = grobid_client.tei_to_parsed("sample:tei", TEI_XML).tables
    assert tables == ["Table 1 Accuracy on SampleBench.\nMethod | Acc\nSampleEvict | 71.2"]


def test_falls_back_to_full_text_when_headings_are_unusable():
    tei = (
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
        "<div><p>First paragraph without any heading.</p></div>"
        "<div><p>Second paragraph.</p></div>"
        "</body></text></TEI>"
    )
    s = grobid_client.tei_to_parsed("sample:flat", tei).sections
    assert list(s) == ["full_text"]
    assert "First paragraph" in s["full_text"] and "Second paragraph." in s["full_text"]


def test_parse_pdf_posts_to_grobid_and_caches_tei(tmp_path):
    pdf = tmp_path / "abc123.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert b"%PDF-1.4 fake" in request.content
        return httpx.Response(200, text=TEI_XML)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    kw = dict(client=client, grobid_url="http://grobid.test", tei_dir=tmp_path / "tei")
    first = grobid_client.parse_pdf("sample:tei", pdf, **kw)
    second = grobid_client.parse_pdf("sample:tei", pdf, **kw)
    assert calls == ["/api/processFulltextDocument"]
    assert first == second and "method" in first.sections


def test_save_and_load_roundtrip(tmp_path):
    parsed = grobid_client.tei_to_parsed("arxiv:2306.14048", TEI_XML)
    path = grobid_client.save_parsed(parsed, tmp_path)
    assert path.name == "arxiv_2306.14048.json"
    assert grobid_client.load_parsed("arxiv:2306.14048", tmp_path) == parsed


def test_from_abstract():
    meta = PaperMeta(paper_id="s2:x", title="T", abstract="Only the abstract.", abstract_only=True)
    assert grobid_client.from_abstract(meta).sections == {"abstract": "Only the abstract."}


def _pdf_with_image(path: Path, side: int) -> None:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "1 Introduction")
    page = doc.new_page()
    page.insert_text((72, 72), "3 Method overview")
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, side, side))
    pix.clear_with(180)
    page.insert_image(pymupdf.Rect(72, 100, 372, 400), pixmap=pix)
    doc.save(path)
    doc.close()


def test_extract_figures_returns_raster_images(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _pdf_with_image(pdf, side=300)
    assert figures.find_pages(pdf, ["method  OVERVIEW"]) == [1]
    paths = figures.extract_figures(pdf, tmp_path / "figs", pages=[1])
    assert [p.name for p in paths] == ["paper_p2_0.png"]
    assert pymupdf.Pixmap(paths[0]).width == 300


def test_extract_figures_renders_page_when_no_raster_image(tmp_path):
    pdf = tmp_path / "vector.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Title page")
    doc.new_page().insert_text((72, 72), "Figure 1: a vector drawing")
    doc.save(pdf)
    doc.close()
    paths = figures.extract_figures(pdf, tmp_path / "figs")
    assert [p.name for p in paths] == ["vector_p2_page.png"]
