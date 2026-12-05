from app import fixtures
from app.normalize import synonyms
from app.schemas import Evidence, Item, PaperRecord


def test_canonicalize_ignores_case_and_punctuation():
    assert synonyms.canonicalize("needle in a haystack", "dataset") == "Needle-in-a-Haystack"
    assert synonyms.canonicalize(" NIAH ", "dataset") == "Needle-in-a-Haystack"
    assert synonyms.canonicalize("Llama 2 7B", "model") == "Llama-2-7B"
    assert synonyms.canonicalize("heavy-hitter  oracle", "method") == "H2O"


def test_versions_are_not_merged():
    assert synonyms.canonicalize("LongBench", "dataset") == "LongBench"
    assert synonyms.canonicalize("LongBench-v2", "dataset") == "LongBench v2"
    assert synonyms.canonicalize("Llama-2-13B", "model") != synonyms.canonicalize("Llama-2-7B", "model")


def test_unknown_names_and_types_pass_through():
    assert synonyms.canonicalize("  Brand  New Method ", "method") == "Brand New Method"
    assert synonyms.canonicalize("NIAH", "method") == "NIAH"  # an alias only counts for its own type
    assert synonyms.canonicalize("x", "no_such_type") == "x"


def test_aliases_start_with_the_canonical_name():
    assert synonyms.aliases("NIAH", "dataset")[:2] == ["Needle-in-a-Haystack", "NIAH"]
    assert synonyms.aliases("Unknown", "dataset") == ["Unknown"]


def test_table_has_no_name_under_two_canonicals():
    for entity_type in synonyms.load_table():
        synonyms._lookup(entity_type)  # raises on a clash


def test_normalize_record_merges_duplicates_and_keeps_evidence():
    ev = Evidence(quote="We test on NIAH.", section="experiments")
    record = PaperRecord(
        paper_id="sample:n",
        datasets=[
            Item(value="NIAH", evidence=ev),
            Item(value="needle-in-a-haystack", evidence=Evidence(quote="other", section="results")),
            Item(value="LongBench", evidence=ev),
        ],
    )
    out = synonyms.normalize_record(record)
    assert [d.value for d in out.datasets] == ["Needle-in-a-Haystack", "LongBench"]
    assert out.datasets[0].evidence == ev
    assert [d.value for d in record.datasets][0] == "NIAH"  # the input is not modified


def test_suggest_merges_proposes_near_duplicates_only():
    names = ["SampleEvict", "Sample-Evict (ours)", "SampleEvicts", "LongBench", "LongBench v2", "KIVI"]
    pairs = synonyms.suggest_merges(names, "method", threshold=0.75)
    assert ("SampleEvict", "SampleEvicts") in [(a, b) for a, b, _ in pairs]
    assert not any({"LongBench", "LongBench v2"} == {a, b} for a, b, _ in pairs)
    assert all("KIVI" not in (a, b) for a, b, _ in pairs)


def test_suggest_merges_with_an_embedding_function():
    vectors = {"alpha": [1.0, 0.0], "alfa": [0.99, 0.1], "beta": [0.0, 1.0]}
    pairs = synonyms.suggest_merges(list(vectors), "method", embed=lambda names: [vectors[n] for n in names])
    assert [(a, b) for a, b, _ in pairs] == [("alfa", "alpha")]


def test_cli_runs_on_fixtures(capsys):
    synonyms.main([str(fixtures.FIXTURES / "records.json")])
    assert "[method]" in capsys.readouterr().out
