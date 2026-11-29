# System Architecture: Research Gap Analyzer

*Draft 2026-11-20. API limits and prices checked on this date. Re-check before the report.*

## 1. The big picture

```
                    ┌──────────────────────────── Streamlit dashboard ────────────────────────────┐
                    │  topic box · coverage heatmap · architecture view/diff · gap cards · costs   │
                    └───────────────▲──────────────────────────────────────────────────────────────┘
                                    │ reads (SQL / FastAPI)
┌──────────┐   ┌──────────┐   ┌─────┴────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌──────────┐
│ 1 INGEST │ → │ 2 PARSE  │ → │3 EXTRACT │ → │4 NORMALIZE│ → │5 COVERAGE │ → │6 VERIFY   │ → │7 GAP     │
│ arXiv,   │   │ GROBID → │   │ LLM per  │   │ merge     │   │ method ×  │   │ re-search │   │ CARDS    │
│ Semantic │   │ sections,│   │ paper →  │   │ synonyms  │   │ dataset × │   │ empty     │   │ LLM over │
│ Scholar  │   │ figures, │   │ JSON +   │   │ (MQA =    │   │ task      │   │ cells,    │   │ records +│
│          │   │ tables   │   │ quotes + │   │ multi-    │   │ matrix    │   │ newer     │   │ evidence │
│          │   │          │   │ arch     │   │ query)    │   │           │   │ papers    │   │          │
└────┬─────┘   └────┬─────┘   └────┬─────┘   └─────┬─────┘   └─────┬─────┘   └─────┬─────┘   └────┬─────┘
     └──────────────┴──────────────┴───── Postgres + pgvector (one database) ─────┴──────────────┘
                                         PDFs on disk, named by file hash
```

Everything is **Python**. Each box is a separate module with a clear input and output, so 3 people can build in parallel.

## 2. Tools and APIs

| Step | Tool / API | Why | Limits to know |
|------|-----------|-----|----------------|
| Find papers | **Semantic Scholar Graph API** (free; request an API key) | Search, metadata, abstracts, citations, open-access PDF links, and **free SPECTER2 embeddings** per paper | Search: 100 results per page. Batch lookup: up to 500 paper IDs per request. With a key, plan on about 1 request/second. |
| Find papers | **arXiv API** (free, no key) | Full PDFs for most ML papers | Wait 3 seconds between calls. Up to 2,000 results per query. |
| Backup | OpenAlex (free) | Wider coverage, good for the "closed-later" check | |
| Parse PDFs | **GROBID** (runs locally in Docker) | Built for scientific papers: gives sections (abstract, method, experiments, limitations), references and tables as XML | Roughly 1–3 seconds per paper |
| Figures | **PyMuPDF** | Pull the architecture figure out as an image for the vision model | |
| LLM | **Claude API** (Anthropic Python SDK) behind a small provider layer | Structured JSON output, vision for figures, batch discount, 1M-token context | See §4 |
| Embeddings | SPECTER2 vectors from Semantic Scholar, or `sentence-transformers` locally | Clustering, similarity search, synonym merging | Free |
| Storage | **Postgres + pgvector** (Docker Compose) | One database for structured data **and** vectors | |
| Clustering / layout | UMAP + HDBSCAN | Topic map | |
| UI | **Streamlit** + Plotly (charts) + Graphviz/Mermaid (architecture diagrams) | Fast to build, Python only | |
| Tests / CI | pytest + GitHub Actions | Regression gate on extraction quality | |

## 3. How many papers can we send at a time?

There are three different "at a time" questions:

**a) Fetching papers:** no real limit for our scale. Semantic Scholar's batch endpoint takes 500 IDs in one request, so a 50–200 paper set takes seconds to minutes.

**b) Extraction (the LLM reads each paper): one paper per request, many requests in parallel.**
- The model's 1M-token context *could* hold about 60–80 full papers at once. **Don't do that.** Accuracy drops, the model mixes up which paper said what, and you can't trace the evidence.
- One paper (about 8–15K tokens of text) per request gives clean, traceable output.
- Run 5–10 requests in parallel (`asyncio`), limited by your API rate limit, **or** submit all papers through the **Message Batches API**: asynchronous, **50% cheaper**, results usually back within an hour. Use batch for the full run and live calls while developing.

**c) Gap synthesis (the LLM looks across all papers): all papers in one request, as structured records.** By this point each paper is a compact JSON record (about 0.5–1K tokens), so **200+ papers fit in a single request**. The model reasons over the coverage matrix and records instead of raw PDFs.

## 4. Cost estimate (50 papers)

| Model | Price per 1M tokens (input / output) | ~Cost for 50 papers* | With Batch (−50%) |
|-------|-----------------------------------|-----------------------|-------------------|
| Claude Opus 5.5 | $4 / $20 | ~$4.40 | ~$2.20 |
| Claude Sonnet 5.5 | $2 / $10 | ~$2.20 | ~$1.10 |
| Claude Haiku 5.5 | $0.10 / $0.50 | ~$0.11 | ~$0.06 |

\*Assumes about 12K input tokens and 2K output tokens per paper for the text pass. The figure pass and synthesis add a little more.

**How to choose:** run the 15–20 hand-labeled papers through 2–3 models and compare extraction F1 against cost. That comparison is a results table for your report by itself. Prompt caching cuts the cost of the fixed instructions and schema that repeat in every request.

## 5. How information is extracted (per paper)

```
PDF ──GROBID──► sections{abstract, intro, method, experiments, limitations, conclusion}
                + tables + architecture figure (PNG)
     │
     ├─ Pass 1: TEXT EXTRACTION  (one LLM call, structured JSON output)
     │     input:  sections text + the JSON Schema
     │     output: PaperRecord {research_question, methods[], datasets[], tasks[], metrics[],
     │             results[], limitations[], future_work[]}. Every item carries
     │             {value, quote, section}.
     │
     ├─ Pass 2: ARCHITECTURE  (one LLM call with vision)
     │     input:  method section + hyperparameter table + architecture figure image
     │     output: ArchitectureGraph {nodes[{id, type, params}], edges[], repeat_blocks, pos_encoding,
     │             reported_param_count}
     │
     └─ CHECKS (plain Python, no LLM)
           1. Schema validation → if it fails, retry once with the error message
           2. Quote check: every quote must actually appear in the paper text (fuzzy match ≥ 90%).
              Items with no matching quote are dropped or flagged. This is the anti-hallucination guard.
           3. Abstract-only papers are flagged (lower confidence)
           4. Architecture: count parameters from the graph → compare with reported_param_count
```

**Why quotes go inside the JSON:** Claude's built-in citation feature can't be combined with structured JSON output. So we ask for a `quote` field on each item and **check it ourselves in Python**. That's cheaper, deterministic, and makes a good interview story.

## 6. How it's stored (Postgres)

| Table | What's in it | Key columns |
|-------|--------------|-------------|
| `papers` | One row per paper | id, s2_id, arxiv_id, title, year, venue, pdf_hash, abstract_only, specter_embedding (vector) |
| `sections` | Parsed text chunks | paper_id, section_name, text, embedding (vector) |
| `extractions` | Raw LLM output | paper_id, pass (text/arch), **model, prompt_version, schema_version**, json (JSONB), tokens, cost, latency |
| `entities` | Normalized names | id, type (method/dataset/task/component), canonical_name, aliases[] |
| `paper_entities` | Links papers to entities, with evidence | paper_id, entity_id, role, quote, section, verified (bool) |
| `arch_graphs` | Architecture graphs | paper_id, graph (JSONB), param_count_computed, param_count_reported |
| `coverage_cells` | The matrix (a SQL view over paper_entities) | method_id, dataset_id, task_id, paper_count, status |
| `verifications` | Empty-cell re-search results | cell, query_used, hits[], label (confirmed-empty / retrieval-miss / closed-later) |
| `gap_cards` | Final output | claim, type, evidence[], contradicting[], confidence, feasibility, run_id |
| `runs` | Every pipeline run | run_id, topic, paper_ids, model, total_cost, total_time |

**Storage and caching (the optimization you asked about):**
- **Extract once:** `extractions` is keyed by (pdf_hash, model, prompt_version, schema_version). If nothing changed, re-running costs $0.
- **Incremental:** adding 5 papers runs extraction only on those 5, then refreshes the coverage view.
- **Size:** 200 papers ≈ a few hundred MB of PDFs plus under 50 MB in Postgres. Storage isn't a constraint at this scale.

## 7. Repo layout

```
gap-analyzer/
  app/
    ingest/        semantic_scholar.py, arxiv.py
    parse/         grobid_client.py, figures.py
    extract/       schemas.py (pydantic), text_pass.py, arch_pass.py, quote_check.py
    providers/     base.py, anthropic_provider.py        # provider layer
    normalize/     synonyms.py, merge.py
    analyze/       coverage.py, verify_cells.py, contradictions.py
    synthesize/    gap_cards.py, baseline_single_prompt.py
    db/            models.py, migrations/
  ui/              streamlit_app.py, views/ (heatmap, architecture, gaps)
  evals/           golden/, test_extraction.py, test_arch.py, test_quotes.py
  docker-compose.yml   (postgres+pgvector, grobid)
  README.md  CLAUDE.md  .github/workflows/ci.yml
```

## 8. Build order (matches the team plan)
1. Docker Compose (Postgres + GROBID) + `schemas.py`, **Day 1, together**
2. Ingest → parse → text extraction on 5 papers, end to end, ugly is fine
3. Scale to 50 papers via Batch. Normalize names. Coverage view.
4. Architecture pass, quote check, verification, gap cards
5. Dashboard views + evals + CI
