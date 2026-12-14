# Research Gap Analyzer

Give it a set of papers on one research topic. It reads every paper, maps **which methods were tested on which benchmarks**, and writes **gap cards**: candidate research gaps, each backed by quotes from the papers.

COMS 6998 (LLM-Based Generative AI) final project, Columbia University, Fall 2026.

**Want to see it quickly?** Follow [Set up locally](#set-up-locally). The dashboard opens with our real results on 100 papers. No API key is needed.

## The problem

Finding a research gap means reading dozens of papers and remembering what each one did *not* try. Asking an LLM for gaps in a single prompt is fast, but the answer comes without evidence, so it is hard to check.

Our approach: extract structured facts from each paper first, keep only facts whose quote can be found in the paper, then look for gaps across those facts.

## How it works

```mermaid
flowchart LR
    A[Papers<br/>arXiv PDFs] --> B[Extract<br/>methods, datasets,<br/>limitations, architecture]
    B --> C[Verify<br/>is every quote<br/>in the paper?]
    C --> D[Compare<br/>method × benchmark<br/>coverage matrix]
    D --> E[Gap cards<br/>claim + quotes]
    E --> F[Judge<br/>a different model<br/>checks each card]
    F --> G[Dashboard]
```

| Step | What happens | Uses an LLM? | Code |
|------|--------------|:---:|------|
| 1. Collect | Download papers and split them into sections | No | `app/ingest/`, `app/parse/` |
| 2. Plan | Choose the comparison axes for the topic | Yes | `app/schema_agent.py` |
| 3. Extract | Read one paper at a time; every fact carries a quote | Yes | `app/extract/`, `app/facet_extract.py` |
| 4. Verify | Drop facts whose quote is not in the paper; a second check looks at datasets | Both | `app/extract/quote_check.py`, `app/verify_llm.py` |
| 5. Compare | Merge spelling variants and build the coverage matrices | No | `app/normalize/`, `app/analyze/` |
| 6. Find gaps | Turn empty cells and shared limitations into gap cards | Yes | `app/synthesize/` |
| 7. Judge | A different model checks each card against its quotes | Yes | `app/judge.py` |

One orchestrator (`app/orchestrator.py`) runs steps 2–7 with no human input. It saves every step, so an interrupted run picks up where it stopped. It also runs a **single-prompt baseline** on the same papers for comparison.

## Results

We ran the full pipeline on two topics with 50 papers each. Haiku and Sonnet are the models that read the papers.

| | KV cache compression (Sonnet) | Speculative decoding (Sonnet) | Speculative decoding (Haiku) |
|---|:---:|:---:|:---:|
| Run folder in [`results/`](results) | `kv-final-50` | `spec-final-50` | `spec-dev-50` |
| Facts whose quote was found in the paper | 99.5% | 99.7% | 99.5% |
| Gap cards | 15 | 15 | 15 |
| Judge: supported / partly / unsupported | 8 / 7 / 0 | 14 / 1 / 0 | 9 / 6 / 0 |
| Time | 7.7 min | 7.0 min | 6.9 min |
| Cost | $7.41 | $6.69 | $0.45 |

Time and cost for the Haiku run are for its first full pass.

**Extraction accuracy:** against 8 labeled KV cache papers (labels drafted by Claude, then reviewed by hand), F1 is 0.47 with Haiku and 0.41 with Sonnet when paraphrases count as matches (0.26 and 0.22 with exact wording). Sonnet costs 12–15 times more per paper and showed no clear gain on this small sample.

Full numbers: [docs/notes/performance.md](docs/notes/performance.md).

**Analysis scripts** are in the [`evals/`](evals) folder. They compute the scores above: extraction accuracy, paraphrase matching, architecture checks and per-run summaries. See [evals/README.md](evals/README.md) for what each one does.

## Set up locally

You need **Python 3.10 or newer** and **git**. No GPU, database or Docker is required.

**1. Get the code**

```bash
git clone https://github.com/trishnasharma/research-gap-analyzer.git
cd research-gap-analyzer
```

**2. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install**

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Don't skip the pip upgrade: the version that ships with some Python 3.10 installs is too old. If anything else goes wrong, see the [troubleshooting guide](docs/troubleshooting.md).

**4. Open the dashboard**

```bash
streamlit run ui/streamlit_app.py
```

It opens at http://localhost:8501. Pick a topic to see its latest run. Older runs are in the sidebar.

| Tab | What it shows |
|-----|---------------|
| Coverage | Which methods were tested where; choose a row and column to see the papers and quotes |
| Gap cards | Each candidate gap with its evidence and the judge's verdict |
| Architectures | Model diagrams, side-by-side comparison, a 3D view and memory estimates |
| Results | Evaluation metrics for the run |
| Run log | Time, tokens and cost of each step |

**5. Check the install (optional)**

```bash
pytest -q                                                    # tests: no network or API key
python -m app.orchestrator --fixtures --run-id offline-demo  # full pipeline on sample data, free
```

## Run it on real papers

This step calls the Claude API and **costs money**. Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`. Never commit `.env`.

```bash
# Download and parse the papers (free)
python -m app.ingest.run --limit 2

# Try 2 papers first
python -m app.orchestrator --parsed-dir data/parsed --limit 2

# All 50 papers
python -m app.ingest.run
python -m app.orchestrator --parsed-dir data/parsed                # Haiku, about $0.50
python -m app.orchestrator --parsed-dir data/parsed --tier final   # Sonnet, about $7
```

For the second topic:

```bash
python -m app.ingest.run --seeds data/seed_ids_spec.txt --data-dir data/topics/spec-decoding
python -m app.orchestrator --topic spec-decoding
```

Runs are saved in `data/runs/<run-id>/` and appear in the dashboard.

- **Another topic:** add an entry in [`app/topics.py`](app/topics.py) and a list of arXiv ids.
- **Models:** set per role in [`app/config.py`](app/config.py), or override them in `.env`.
- **Better PDF parsing (optional):** `docker compose up -d grobid` starts GROBID. Without it, the built-in PyMuPDF parser is used.

## Limitations

- **"No paper tests X on Y" cards are often wrong.** We checked the 13 such cards from the two Sonnet runs against the papers, and 8 were contradicted by another paper in the same set. Extraction often misses methods that a paper uses only as comparison baselines, so an empty cell can mean a missed fact. The judge cannot catch this, because it sees only the quotes on the card.
- **The search covers only the 50 papers of each topic.** The wider literature search (`--search`) was off in the reported runs. Treat every card as a lead to check.
- **The labeled set is small:** 8 papers, all on KV cache compression. The speculative decoding labels are unreviewed drafts and are not used in any score.
- **The model a paper builds on is often ambiguous.** It matched our label in 5 of 8 papers with Sonnet and 4 of 8 with Haiku.

## Repository layout

```
app/        the pipeline
ui/         Streamlit dashboard
evals/      analysis scripts, metrics, labeled papers, labeling guide
results/    saved runs behind the numbers above
fixtures/   sample data for tests and the offline run
tests/      test suite
docs/       design documents and notes
data/       seed paper lists (downloads and new runs land here, not in git)
```

More detail: [troubleshooting](docs/troubleshooting.md), [pipeline design](docs/agent-design.md), [system architecture](docs/architecture.md), [evaluation](evals/README.md), [how gap cards are made](docs/notes/gap-cards.md).

## Team

| Member | Main area |
|--------|-----------|
| Jianchen Lyu | Paper collection, parsing, name merging, gap verification, labeling |
| Divanshu Maheshwari | Extraction, coverage matrix, gap cards, baseline |
| Trishna Sharma | Orchestrator, schema agent, verifier and judge, evaluation, dashboard |
