from app import fixtures


def test_fixtures_match_schemas():
    assert len(fixtures.papers()) == 4
    assert len(fixtures.records()) == 4
    assert fixtures.arch_graphs()
    assert fixtures.gap_cards()


def test_every_item_has_evidence():
    for r in fixtures.records():
        for item in r.methods + r.datasets + r.limitations:
            assert item.evidence.quote


def test_facet_fixtures_match_schema_1_1():
    from app.facet_extract import FacetExtraction
    from app.schemas import Item, PaperFacets
    from app.schema_agent import ProposedSchema
    from app.schemas import FacetSpec, TopicSchema
    proposed = ProposedSchema(**fixtures.topic_schema_kv())
    schema = TopicSchema(topic="KV", facets=proposed.facets, n_papers=4)
    assert all(isinstance(f, FacetSpec) for f in schema.facets)
    for pid, answer in fixtures.paper_facets_kv()["by_paper"].items():
        ans = FacetExtraction(**answer)
        pf = PaperFacets(paper_id=pid, facets={a.name: a.items for a in ans.facets})
        assert set(pf.facets) == {f.name for f in schema.facets}
    assert Item(value="x", evidence={"quote": "q", "section": "s"}).confidence == "high"
