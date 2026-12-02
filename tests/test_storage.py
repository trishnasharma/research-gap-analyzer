"""File cache tests always run. Postgres tests run only when TEST_DATABASE_URL points at an
empty scratch database (they create the tables from app/db/init.sql and drop them after)."""
import os
import re
from pathlib import Path

import pytest

from app.db import file_cache
from app.schemas import PaperMeta, ParsedPaper

KEY = ("arxiv:2401.00001", "text", "model-a", "text-v1")


def test_file_cache_hits_only_on_the_exact_key(tmp_path):
    kw = dict(pdf_hash="aaa", root=tmp_path)
    assert file_cache.get_extraction(*KEY, **kw) is None
    path = file_cache.save_extraction(*KEY, {"methods": []}, cost_usd=0.01, input_tokens=100, **kw)
    assert ":" not in path.name
    assert file_cache.get_extraction(*KEY, **kw) == {"methods": []}
    assert file_cache.get_extraction(*KEY, pdf_hash="bbb", root=tmp_path) is None
    assert file_cache.get_extraction(*KEY[:3], "text-v2", **kw) is None
    assert file_cache.get_extraction(*KEY, schema_version="9.9", **kw) is None


def test_file_cache_cost_summary(tmp_path):
    for i, model in enumerate(["model-a", "model-a", "model-b"]):
        file_cache.save_extraction(
            f"sample:{i}", "text", model, "text-v1", {}, root=tmp_path,
            input_tokens=1000, output_tokens=200, cost_usd=0.012, latency_ms=900,
        )
    assert file_cache.cost_summary(tmp_path) == [
        {"pass": "text", "model": "model-a", "calls": 2, "input_tokens": 2000,
         "output_tokens": 400, "cost_usd": 0.024, "latency_ms": 1800},
        {"pass": "text", "model": "model-b", "calls": 1, "input_tokens": 1000,
         "output_tokens": 200, "cost_usd": 0.012, "latency_ms": 900},
    ]


@pytest.fixture
def conn():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_DATABASE_URL to run the Postgres tests")
    from app.db import store

    sql = (Path(store.__file__).parent / "init.sql").read_text(encoding="utf-8")
    with store.connect(url) as c:
        has_vector = c.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone()
        if not has_vector:  # plain Postgres: keep every table, drop only the vector type
            sql = re.sub(r"CREATE EXTENSION[^;]*;", "", sql).replace("vector(768)", "float8[]")
        c.execute("DROP SCHEMA IF EXISTS gap_test CASCADE; CREATE SCHEMA gap_test; SET search_path TO gap_test, public")
        c.execute(sql)
        yield c
        c.execute("DROP SCHEMA gap_test CASCADE")


def test_pg_papers_and_sections_roundtrip(conn):
    from app.db import store

    meta = PaperMeta(paper_id="arxiv:2401.00001", title="T", year=2024, arxiv_id="2401.00001", abstract="A")
    store.upsert_paper(conn, meta, pdf_hash="aaa")
    store.upsert_paper(conn, meta.model_copy(update={"title": "T2"}))  # no hash given: the old one is kept
    (got,) = store.get_papers(conn)
    assert (got.title, got.pdf_path, got.abstract_only) == ("T2", "data/pdfs/aaa.pdf", False)

    parsed = ParsedPaper(paper_id=meta.paper_id, sections={"method": "m", "abstract": "a"})
    store.save_parsed(conn, parsed)
    store.save_parsed(conn, parsed.model_copy(update={"sections": {"method": "m2"}}))
    assert store.get_sections(conn, meta.paper_id) == {"method": "m2"}


def test_pg_extract_once_cache_and_costs(conn):
    from app.db import store

    meta = PaperMeta(paper_id="arxiv:2401.00001", title="T")
    store.upsert_paper(conn, meta, pdf_hash="aaa")
    assert store.get_extraction(conn, *KEY) is None
    store.save_extraction(conn, *KEY, {"methods": ["x"]}, input_tokens=1000, output_tokens=200, cost_usd=0.012, latency_ms=900)
    store.save_extraction(conn, *KEY, {"methods": ["y"]}, input_tokens=1000, output_tokens=200, cost_usd=0.012, latency_ms=900)
    assert store.get_extraction(conn, *KEY) == {"methods": ["y"]}
    assert store.get_extraction(conn, *KEY[:3], "text-v2") is None
    assert store.cost_summary(conn) == [
        {"pass": "text", "model": "model-a", "calls": 1, "input_tokens": 1000,
         "output_tokens": 200, "cost_usd": 0.012, "latency_ms": 900},
    ]
    store.upsert_paper(conn, meta, pdf_hash="bbb")  # the PDF changed: cached output is stale
    assert store.get_extraction(conn, *KEY) is None


def test_pg_verifications(conn):
    from app.db import store

    for label in ("confirmed_empty", "retrieval_miss"):
        store.save_verification(conn, "SampleEvict", "SampleBench", label, ["q1", "q2"], [{"title": "t"}],
                                dataset_aliases=["SB"])
    rows = conn.execute("SELECT query_used, hits, label FROM verifications").fetchall()
    assert rows == [("q1 | q2", [{"title": "t"}], "retrieval_miss")]
    assert conn.execute("SELECT aliases FROM entities WHERE type = 'dataset'").fetchone()[0] == ["SB"]
