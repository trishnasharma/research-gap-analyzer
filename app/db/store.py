"""Postgres read/write helpers for the tables in ``init.sql``.

Owner: Person A. Needs ``docker compose up -d db``. Every function takes an open connection
(``connect()``) and leaves committing to the caller, or use ``with connect() as conn:``.

Extract-once cache: an ``extractions`` row is reused while the paper's PDF, the model, the
prompt version and the schema version are all unchanged. The table is keyed by paper_id, so
the PDF part is enforced in ``upsert_paper``: a new pdf_hash deletes that paper's old rows.
"""
from __future__ import annotations

import json
from typing import Any, Optional, Sequence

import psycopg
from psycopg.rows import dict_row

from app import config
from app.schemas import SCHEMA_VERSION, PaperMeta, ParsedPaper

PDF_PATH = "data/pdfs/{pdf_hash}.pdf"


def connect(url: Optional[str] = None) -> psycopg.Connection:
    return psycopg.connect(url or config.DATABASE_URL)


def upsert_paper(
    conn: psycopg.Connection,
    meta: PaperMeta,
    *,
    pdf_hash: Optional[str] = None,
    embedding: Optional[Sequence[float]] = None,
) -> None:
    """Insert or update one paper. ``embedding`` is the 768-d SPECTER2 vector from S2."""
    old = conn.execute("SELECT pdf_hash FROM papers WHERE paper_id = %s", (meta.paper_id,)).fetchone()
    if old and old[0] and pdf_hash and old[0] != pdf_hash:
        conn.execute("DELETE FROM extractions WHERE paper_id = %s", (meta.paper_id,))
    conn.execute(
        """
        INSERT INTO papers (paper_id, title, year, venue, arxiv_id, s2_id, abstract, pdf_hash, abstract_only)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (paper_id) DO UPDATE SET
          title = EXCLUDED.title, year = EXCLUDED.year, venue = EXCLUDED.venue,
          arxiv_id = EXCLUDED.arxiv_id, s2_id = EXCLUDED.s2_id, abstract = EXCLUDED.abstract,
          pdf_hash = COALESCE(EXCLUDED.pdf_hash, papers.pdf_hash), abstract_only = EXCLUDED.abstract_only
        """,
        (meta.paper_id, meta.title, meta.year, meta.venue, meta.arxiv_id, meta.s2_id,
         meta.abstract, pdf_hash, meta.abstract_only),
    )
    if embedding is not None:
        literal = "[" + ",".join(repr(float(x)) for x in embedding) + "]"
        conn.execute("UPDATE papers SET embedding = %s::vector WHERE paper_id = %s", (literal, meta.paper_id))


def get_papers(conn: psycopg.Connection) -> list[PaperMeta]:
    rows = conn.cursor(row_factory=dict_row).execute(
        "SELECT paper_id, title, year, venue, arxiv_id, s2_id, abstract, pdf_hash, abstract_only "
        "FROM papers ORDER BY paper_id"
    ).fetchall()
    out = []
    for row in rows:
        pdf_hash = row.pop("pdf_hash")
        out.append(PaperMeta(**row, pdf_path=PDF_PATH.format(pdf_hash=pdf_hash) if pdf_hash else None))
    return out


def save_parsed(conn: psycopg.Connection, parsed: ParsedPaper) -> None:
    """Replace the paper's rows in ``sections`` (figures and tables stay in the JSON files)."""
    conn.execute("DELETE FROM sections WHERE paper_id = %s", (parsed.paper_id,))
    for name, text in parsed.sections.items():
        conn.execute(
            "INSERT INTO sections (paper_id, section_name, text) VALUES (%s, %s, %s)",
            (parsed.paper_id, name, text),
        )


def get_sections(conn: psycopg.Connection, paper_id: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT section_name, text FROM sections WHERE paper_id = %s ORDER BY section_name", (paper_id,)
    ).fetchall()
    return dict(rows)


def get_extraction(
    conn: psycopg.Connection, paper_id: str, pass_: str, model: str, prompt_version: str,
    *, schema_version: str = SCHEMA_VERSION,
) -> Optional[dict[str, Any]]:
    """The cached LLM output for this exact key, or None if it has to be run."""
    row = conn.execute(
        "SELECT output FROM extractions WHERE paper_id = %s AND pass = %s AND model = %s "
        "AND prompt_version = %s AND schema_version = %s",
        (paper_id, pass_, model, prompt_version, schema_version),
    ).fetchone()
    return row[0] if row else None


def save_extraction(
    conn: psycopg.Connection, paper_id: str, pass_: str, model: str, prompt_version: str,
    output: dict[str, Any], *, schema_version: str = SCHEMA_VERSION,
    input_tokens: Optional[int] = None, output_tokens: Optional[int] = None,
    cost_usd: Optional[float] = None, latency_ms: Optional[int] = None,
) -> None:
    """Store one LLM pass with its usage. ``pass_`` is "text" or "arch"."""
    conn.execute(
        """
        INSERT INTO extractions (paper_id, pass, model, prompt_version, schema_version, output,
                                 input_tokens, output_tokens, cost_usd, latency_ms)
        VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)
        ON CONFLICT (paper_id, pass, model, prompt_version, schema_version) DO UPDATE SET
          output = EXCLUDED.output, input_tokens = EXCLUDED.input_tokens,
          output_tokens = EXCLUDED.output_tokens, cost_usd = EXCLUDED.cost_usd,
          latency_ms = EXCLUDED.latency_ms, created_at = now()
        """,
        (paper_id, pass_, model, prompt_version, schema_version, json.dumps(output),
         input_tokens, output_tokens, cost_usd, latency_ms),
    )


def cost_summary(conn: psycopg.Connection) -> list[dict[str, Any]]:
    """Calls, tokens, cost and latency per (pass, model), for the report's cost table."""
    return conn.cursor(row_factory=dict_row).execute(
        """
        SELECT pass, model, count(*) AS calls,
               COALESCE(sum(input_tokens), 0) AS input_tokens,
               COALESCE(sum(output_tokens), 0) AS output_tokens,
               COALESCE(sum(cost_usd), 0)::float AS cost_usd,
               COALESCE(sum(latency_ms), 0) AS latency_ms
        FROM extractions GROUP BY pass, model ORDER BY pass, model
        """
    ).fetchall()


def upsert_entity(conn: psycopg.Connection, type_: str, canonical_name: str, aliases: Sequence[str] = ()) -> int:
    """Insert or update a normalized entity and return its id."""
    return conn.execute(
        """
        INSERT INTO entities (type, canonical_name, aliases) VALUES (%s, %s, %s)
        ON CONFLICT (type, canonical_name) DO UPDATE SET aliases = EXCLUDED.aliases
        RETURNING entity_id
        """,
        (type_, canonical_name, list(aliases)),
    ).fetchone()[0]


def save_verification(
    conn: psycopg.Connection, method: str, dataset: str, label: str,
    queries: Sequence[str], hits: Sequence[dict[str, Any]],
    *, method_aliases: Sequence[str] = (), dataset_aliases: Sequence[str] = (),
) -> None:
    """Store one empty-cell verification (replaces an earlier one for the same cell)."""
    method_id = upsert_entity(conn, "method", method, method_aliases)
    dataset_id = upsert_entity(conn, "dataset", dataset, dataset_aliases)
    conn.execute("DELETE FROM verifications WHERE method_id = %s AND dataset_id = %s", (method_id, dataset_id))
    conn.execute(
        "INSERT INTO verifications (method_id, dataset_id, query_used, hits, label) VALUES (%s, %s, %s, %s::jsonb, %s)",
        (method_id, dataset_id, " | ".join(queries), json.dumps(list(hits)), label),
    )
