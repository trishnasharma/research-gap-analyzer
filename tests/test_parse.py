from pathlib import Path

import httpx
import pymupdf
import pytest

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


def test_assign_sections_keeps_unnumbered_headings_with_their_parent():
    a = grobid_client.assign_sections
    assert a([("1", "Introduction"), ("", "Contributions"), ("2", "Related Work"), ("3", "SnapKV"),
              ("", "Datasets"), ("4", "Experiments"), ("", "Limitations"), ("", "Acknowledgements"),
              ("A", "Proofs"), ("", "More proofs")]) == [
        "introduction", "introduction", "related_work", "method", "method",
        "experiments", "limitations", "skip", "appendix", "appendix",
    ]


def test_an_analysis_section_before_any_experiments_is_the_method():
    a = grobid_client.assign_sections
    assert a([("1", "Introduction"), ("2", "Background"), ("3", "Analysis of the Attention Distributions"),
              ("4", "Experiments"), ("5", "Analysis"), ("6", "Related Work")]) == [
        "introduction", "related_work", "method", "experiments", "results", "related_work"]


def test_pdf_heading_with_a_short_method_name(tmp_path):
    from app.parse import pdf_text

    assert pdf_text._heading("4 D2O", 12.0, True, 10.0, False) == ("4", "D2O")
    assert pdf_text._heading("4 0.71", 12.0, True, 10.0, False) is None


def test_assign_sections_without_any_numbers_treats_headings_as_top_level():
    a = grobid_client.assign_sections
    assert a([("", "Introduction"), ("", "Token Eviction"), ("", "Experiments"), ("", "Conclusion")]) == [
        "introduction", "method", "experiments", "conclusion",
    ]


def test_assign_sections_handles_ieee_roman_numbering():
    a = grobid_client.assign_sections
    heads = [("I", "INTRODUCTION"), ("II", "BACKGROUND"), ("III", "CACHE DESIGN"), ("A", "Eviction Policy"),
             ("B", "Quantization"), ("IV", "EVALUATION"), ("A", "Setup"), ("V", "CONCLUSION")]
    assert a(heads) == ["introduction", "related_work", "method", "method", "method",
                        "experiments", "experiments", "conclusion"]


def test_split_number_reads_a_number_left_in_the_heading_text():
    s = grobid_client.split_number
    assert s("3. H2O: Heavy-Hitter Oracle") == ("3", "H2O: Heavy-Hitter Oracle")
    assert s("Experiments", "4.") == ("4", "Experiments")
    assert s("4.2 Main Results") == ("4.2", "Main Results")
    assert s("Problem Setup") == ("", "Problem Setup")
    assert grobid_client.canonical_section("Problem Setup") == "method"
    assert grobid_client.canonical_section("Ethics Statement") == "skip"


def _text_pdf(path: Path, rows: list[tuple[str, bool]]) -> None:
    doc = pymupdf.open()
    page, y = doc.new_page(), 60
    for text, heading in rows:
        if y > 760:
            page, y = doc.new_page(), 60
        page.insert_text((72, y), text, fontname="hebo" if heading else "helv", fontsize=12 if heading else 10)
        y += 16
    doc.save(path)
    doc.close()


def test_pdf_text_parser_splits_sections_without_grobid(tmp_path):
    from app.parse import pdf_text

    pdf = tmp_path / "paper.pdf"
    _text_pdf(pdf, [
        ("A Synthetic Paper About Caches", True),
        ("Abstract", True), ("We compress the cache. Placeholder abstract.", False),
        ("1 Introduction", True), ("Long contexts are expen-", False), ("sive to serve.", False),
        ("2 SampleEvict", True), ("We keep the top tokens.", False), ("1 We also list this numbered item in body font.", False),
        ("2.1 Scoring", True), ("Scores come from attention.", False),
        ("3 Experiments", True), ("We evaluate on SampleBench.", False),
        ("Limitations", True), ("Only one model was tested.", False),
        ("References", True), ("[1] Someone. Some paper. 2024.", False),
        ("A Extra Results", True), ("More numbers.", False),
    ])
    s = pdf_text.parse_pdf("sample:pdf", pdf).sections
    assert list(s) == ["abstract", "introduction", "method", "experiments", "limitations", "appendix"]
    assert s["abstract"] == "We compress the cache. Placeholder abstract."
    assert s["introduction"] == "Introduction\nLong contexts are expensive to serve."
    assert "numbered item in body font" in s["method"] and "Scoring\nScores come from attention." in s["method"]
    assert "Some paper" not in "\n".join(s.values())
    assert s["appendix"] == "Extra Results\nMore numbers."


def test_pdf_text_parser_falls_back_to_full_text(tmp_path):
    from app.parse import pdf_text

    pdf = tmp_path / "flat.pdf"
    _text_pdf(pdf, [("Just some text without any headings.", False), ("A second line.", False)])
    assert pdf_text.parse_pdf("sample:flat", pdf).sections == {
        "full_text": "Just some text without any headings. A second line."
    }


SAMPLES = Path(__file__).parent / "samples"


@pytest.mark.parametrize("name", ["latex_single_column.pdf", "latex_two_column.pdf"])
def test_pdf_text_parser_on_latex_typeset_papers(name, tmp_path):
    """Real pdflatex output (source: samples/latex_body.tex): split numbers, wrapped headings,
    a vector figure, a table, references and an appendix, in Computer Modern and in Times."""
    from app.parse import pdf_text

    s = pdf_text.parse_pdf("sample:latex", SAMPLES / name).sections
    assert list(s) == ["abstract", "introduction", "related_work", "method", "experiments",
                       "limitations", "conclusion", "appendix"]
    assert s["abstract"].startswith("We study a synthetic key-value cache compression method")
    assert s["method"].startswith("SampleEvict: Evicting Sample Tokens\nOur method keeps the top tokens")
    assert "Scoring Rule" in s["method"] and "Budget Allocation" in s["method"]
    assert "run-in paragraph heading, which should stay in the introduction." in s["introduction"]
    assert "A Survey of these methods is given elsewhere." in s["related_work"]  # not read as appendix A
    assert "Why Does It Work?" in s["experiments"] and "Main Results" in s["experiments"]
    assert s["limitations"] == "Limitations\nWe did not test contexts beyond 32K tokens, and only one model family was used."
    assert s["appendix"] == "Proof Details\nThe proof is a placeholder.\n\nExtra Ablations\nMore numbers appear here."
    everything = "\n".join(s.values())
    assert "Some eviction paper" not in everything and "thank nobody" not in everything
    assert "expensive, and many compression methods" in everything  # sentences survive line breaks

    pdf = SAMPLES / name
    pages = figures.find_pages(pdf, [s["method"].split("\n", 1)[0]])
    figs = figures.extract_figures(pdf, tmp_path, pages=pages)
    assert pages and len(figs) == 1 and figs[0].name.endswith("_page.png")  # the figure is vector: page render
