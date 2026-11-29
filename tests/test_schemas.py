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
