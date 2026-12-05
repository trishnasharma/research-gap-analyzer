"""Seed-list builder for new topics (app/ingest/seeds.py), offline."""
from app.ingest import semantic_scholar
from app.ingest.seeds import TOPICS, Candidate, TopicSearch, collect, family, hand_added, render, select
from app.schemas import PaperMeta

SPEC = TopicSearch(name="Speculative decoding", queries=["q"], must_match=r"speculat",
                   families=[("draft heads", r"\bheads?\b"), ("tree verification", r"\btree\b")],
                   default_family="draft model", years=(2020, 2026),
                   drop={"2400.00003": "off-topic"}, include={"2400.00009": "missed by search"})


def cand(aid, title, cites, date="2024-01-01", abstract=""):
    return Candidate(aid, title, abstract, date, cites, "s2")


def test_select_filters_ranks_dedupes_and_applies_review():
    cands = [cand("2400.00001", "Speculative decoding with heads", 10),
             cand("2400.00001v2", "Speculative decoding with heads", 50),     # same paper, higher count wins
             cand("2400.00002", "A survey of speculative decoding", 99),       # survey: listed apart
             cand("2400.00003", "Speculative arithmetic", 80),                 # dropped in review
             cand("2400.00004", "Unrelated attention paper", 70),              # no topic match
             cand("2400.00005", "Speculative sampling", 5, date="2019-05-01"), # outside years
             cand("2400.00006", "Speculative tree verification", 20)]
    added = [Candidate("2400.00009", "Speculative classic", "", "2023", -1, "hand")]
    chosen, surveys = select(cands, SPEC, n=2, added=added)
    assert [c.arxiv_id for c in chosen] == ["2400.00001", "2400.00009"]
    assert chosen[0].citations == 50
    assert [c.arxiv_id for c in surveys] == ["2400.00002"]


def test_family_prefers_title_then_abstract():
    assert family(cand("1", "Medusa heads", 1), SPEC) == "draft heads"
    assert family(cand("1", "Fast decoding", 1, abstract="we build a token tree"), SPEC) == "tree verification"
    assert family(cand("1", "Fast decoding", 1), SPEC) == "draft model"


def test_collect_falls_back_to_openalex_when_s2_refuses():
    def s2(q, n, raw_dir=None):
        raise semantic_scholar.SemanticScholarError("429")
    def oa(q, n, raw_dir=None):
        return [{"title": "Speculative decoding", "publication_date": "2024-02-01", "cited_by_count": 3,
                 "ids": {"openalex": "W1"}, "primary_location": {"landing_page_url": "https://arxiv.org/abs/2402.00001"}},
                {"title": "No arXiv id", "ids": {}}]
    cands, notes = collect(SPEC, s2=s2, oa=oa)
    assert [c.arxiv_id for c in cands] == ["2402.00001"] and "OpenAlex" in notes[0]


def test_hand_added_reads_titles_from_arxiv_and_render_marks_them():
    def fetch(ids, raw_dir=None):
        return [PaperMeta(paper_id="arxiv:2400.00009", title="Speculative classic", year=2023, arxiv_id="2400.00009")]
    added = hand_added(SPEC, fetch=fetch)
    text = render(SPEC, added, [], [], today="2026-12-05")
    assert "arxiv:2400.00009  # 2023 | draft model | added by hand | Speculative classic" in text
    assert "# arxiv:2400.00003  # off-topic" in text


def test_spec_decoding_topic_is_reviewed():
    spec = TOPICS["spec-decoding"]
    assert spec.drop and spec.include and not set(spec.drop) & set(spec.include)
