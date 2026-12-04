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

### Running the whole pipeline

The orchestrator runs every step in order with no human step, saves each step's output under `data/runs/<run-id>/`, and resumes where it stopped ([design](docs/agent-design.md)).

```bash
python -m app.orchestrator --fixtures                              # offline, no API key, no cost
python -m app.orchestrator --parsed-dir data/parsed --limit 2      # smoke test on 2 papers (Haiku)
python -m app.orchestrator --parsed-dir data/parsed                # dev run (Haiku)
python -m app.orchestrator --parsed-dir data/parsed --tier final   # final run for the report (Sonnet)
```

### Dashboard

```bash
streamlit run ui/streamlit_app.py      # opens http://localhost:8501
```

The sidebar picks the data: **Dummy data (preview)** shows the full interface with made-up numbers
(clearly marked), and every finished run folder in `data/runs/` appears by name. A free run to look at:
`python -m app.orchestrator --fixtures --run-id fixtures-demo`. Tabs: Coverage (any matrix, click a
cell for its papers and quotes, gap card alongside), Architectures, Gap cards, Results, Run log.

## Models

All LLM calls go to the **Claude API** (Anthropic) through `app/providers/`, using `ANTHROPIC_API_KEY` from `.env`. No GPU is needed; only the API calls cost money. The model for each pipeline role is set per run tier in [`app/config.py`](app/config.py) (`MODEL_TIERS`) and can be changed in `.env` without touching code.

| Role | `--tier dev` (default: development and base runs) | `--tier final` (the run in the report) |
|------|-----------|-------------|
| Schema agent, extraction, gap cards | Claude Haiku 5.5 (`claude-haiku-5-5`) | Claude Sonnet 5.5 (`claude-sonnet-5-5`) |
| Verifier's second opinion | Claude Haiku 5.5 | Claude Haiku 5.5 (a different model from the extractor) |
| Judge (checks gap cards against their quotes) | Claude Sonnet 5.5 | Claude Opus 5.5 (`claude-opus-5-5`); never the model that wrote the cards |

`.env` keys: `DEV_MODEL`, `FINAL_MODEL`, `FINAL_JUDGE_MODEL`. `--model <id>` forces one model for every role. Each run records its tier and models in `data/runs/<run-id>/run.json`, and a run folder can't be reused with different models.

Rough cost for 50 papers (prices as of 2026-12, per million tokens: Haiku 5.5 $0.10 in / $0.50 out, Sonnet 5.5 $2 / $10, Opus 5.5 $4 / $20): a dev run is well under $1, a final run about $5–7, plus the cost of the judge. The run summary and `usage.jsonl` show the actual tokens and cost of every run.

Shared contracts: [`app/schemas.py`](app/schemas.py) (data types) and [`app/db/init.sql`](app/db/init.sql) (tables). Design: [`docs/architecture.md`](docs/architecture.md). How we work: [`docs/WORKFLOW.md`](docs/WORKFLOW.md). Who does what: [`docs/ROLES.md`](docs/ROLES.md).

## Status

| Milestone | Target | Status |
|-----------|--------|--------|
| M0 Kickoff: topic, schemas, repo | Fri 11/21 | 🟡 |
| M1 Data flows: ingest + extraction + dashboard on samples | Tue 11/25 | ⬜ |
| M2 Full pipeline on real papers + baseline | Sat 11/29 | ⬜ |
| M3 Verification + evals | Tue 12/2 | ⬜ |
| M4 Freeze: results, README, report | Wed 12/3 | ⬜ |
