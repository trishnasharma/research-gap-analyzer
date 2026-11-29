# Research Gap Analyzer

Give it a research topic. It collects the papers, extracts what each one did (methods, datasets, architectures, limitations) with quotes as evidence, builds a **method × dataset coverage matrix**, **verifies** whether empty cells are real gaps or just retrieval misses, and produces **gap cards** backed by cited evidence. It also turns paper architectures into **diagrams you can compare**.

COMS 6998 (LLM-Based Generative AI) final project, Columbia University, Fall 2026.

**Demo topic:** KV-cache compression for LLM inference (2023–2026).

> **Research question:** given the same papers, does structured extraction + coverage analysis produce candidate gaps that experts rate as more useful, specific and better evidenced than a single-prompt LLM?

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # add your API keys
pytest -q                     # runs on sample data, no keys needed
streamlit run ui/streamlit_app.py   # dashboard on sample data
docker compose up -d          # Postgres+pgvector and GROBID, when you need them
```

## Pipeline

| Step | Module | Owner |
|------|--------|-------|
| 1 Ingest (Semantic Scholar, arXiv) | `app/ingest/` | A |
| 2 Parse (GROBID sections, figures) | `app/parse/` | A |
| 3 Extract (LLM → JSON with quotes; architecture graph) | `app/extract/` | B |
| 4 Normalize names | `app/normalize/` | A |
| 5 Coverage matrix | `app/analyze/coverage.py` | B |
| 6 Verify empty cells | `app/analyze/verify_cells.py` | A |
| 7 Gap cards + baseline | `app/synthesize/` | B |
| Evals | `evals/` | C |
| Dashboard | `ui/` | C |

Shared contracts: [`app/schemas.py`](app/schemas.py) (data types) and [`app/db/init.sql`](app/db/init.sql) (tables). Design: [`docs/architecture.md`](docs/architecture.md). How we work: [`docs/WORKFLOW.md`](docs/WORKFLOW.md). Who does what: [`docs/ROLES.md`](docs/ROLES.md).

## Status

| Milestone | Target | Status |
|-----------|--------|--------|
| M0 Kickoff: topic, schemas, repo | Fri 11/21 | 🟡 |
| M1 Data flows: ingest + extraction + dashboard on samples | Tue 11/25 | ⬜ |
| M2 Full pipeline on real papers + baseline | Sat 11/29 | ⬜ |
| M3 Verification + evals | Tue 12/2 | ⬜ |
| M4 Freeze: results, README, report | Wed 12/3 | ⬜ |
