# Person A notes (data & verification)

## How to run my steps
```bash
pip install -e ".[dev]"

# 1-2. seed ids -> metadata -> PDFs -> data/parsed/*.json (+ figures). Try 3 papers first.
python -m app.ingest.run --seeds data/seed_ids.txt --limit 3
python -m app.ingest.run --seeds data/seed_ids.txt

# 4. after extraction: print name-merge suggestions to review, then edit synonyms.yaml
python -m app.normalize.synonyms data/extractions/records.json

# 6. label the empty cells (builds the matrix from the records itself) + sheet for the hand check
python -m app.analyze.verify_cells --records data/extractions/records.json \
    --cutoff YYYY-MM-DD --review-sheet data/review.csv
```
`data/seed_ids.txt` is one arXiv id per line (`2306.14048` or `arxiv:2306.14048`); `#` starts a comment.

Everything is cached on disk (`data/raw`, `data/pdfs/index.json`, `data/tei`,
`data/verifications.json`), so a re-run only does the missing work. Delete the cache file to
force a re-fetch. `data/ingest_report.json` says how each paper was parsed.

### What needs a key or a service, and what happens without it
| Thing | Without it | Set in `.env` |
|---|---|---|
| Semantic Scholar key | The API answers 429 almost every time (seen 2026-12-02). Metadata falls back to the arXiv API automatically; verification drops Semantic Scholar after two failing cells and carries on with OpenAlex. | `SEMANTIC_SCHOLAR_API_KEY` |
| OpenAlex key (free) | All requests from one IP share a small daily budget, about 100 searches. A full verification run needs more: get a key at https://openalex.org/settings/api. | `OPENALEX_API_KEY` |
| GROBID (`docker compose up -d grobid`) | PDFs are parsed with the built-in PyMuPDF parser instead (`app/parse/pdf_text.py`). Noisier: figure captions and table cells stay in the text. | `GROBID_URL` |

## Decisions
- **Section mapping** (`assign_sections`, shared by both parsers). Top-level headings are
  matched by keyword. One that matches nothing right after the introduction / related work is
  the method section (papers name it after the method). Subsections, and unnumbered headings
  inside a numbered paper, stay with their parent; an explicit "Limitations" / "Conclusion"
  starts its own section. Lettered sections and GROBID's annex are `appendix`.
  Acknowledgements, ethics and impact statements are dropped. IEEE numbering (I, II, III with
  lettered subsections) is recognized from the first two numbers.
- **Full-text fallback.** If a paper ends up with neither `method` nor `experiments`, its
  sections are `{abstract, full_text}` and `app.ingest.run` prints its id for a check by eye.
  `full_text` replaces the sections rather than sitting next to them, because the text pass
  joins every section into the prompt and would otherwise send the paper twice.
- **Figures.** Embedded raster images, largest first. Vector figures are not listed as images
  by PyMuPDF, so then the pages with a "Figure N" caption are rendered whole.
- **Normalization never merges on similarity alone.** Similar names are printed as suggestions;
  approved ones go into `app/normalize/synonyms.yaml`. Names whose numbers differ are never
  suggested (LongBench vs. LongBench v2). "H2O (Heavy-Hitter Oracle)" and "Heavy-Hitter Oracle
  (H2O)" both resolve through the bracket.
- **Verification never guesses.** A cell is labeled only if at least one source answered. If
  every search failed it stays `unverified_empty` with the errors recorded, and the next run
  retries it. Otherwise a rate limit would turn into a page of fake "confirmed" gaps.
- **Name matching in titles and abstracts.** LaTeX and subscripts are stripped first (arXiv
  writes "H$_2$O"). Names of five letters or fewer must match case exactly (CaM, GEAR, RULER),
  longer ones ignore case. "LongBench" does not match inside "LongBench v2".
- **Extract-once cache.** `app/db/store.py` for Postgres, `app/db/file_cache.py` for working
  without Docker; same calls. Changing a paper's `pdf_hash` drops its cached extractions.

## What has and has not been tested
- Unit tests: 73 pass with no network (`pytest -q`). Postgres tests run when
  `TEST_DATABASE_URL` is set and passed against Postgres 16.
- **Real run on the seed set (2026-12-02).** All 50 seed PDFs were downloaded from arXiv and
  parsed with the PyMuPDF parser (GROBID was not available). 49 papers came out with section
  structure and a method section; 1 (arxiv:2412.03213, IEEE layout) fell back to `full_text`.
  48 have an experiments section and the other structured paper has results. 77 figure files.
  Of 30 sentences taken from the raw text of 10 PDFs, the project's quote check found 29 in
  the parsed text. That run found two parser bugs (a heading named "4 D2O" was rejected; an
  "Analysis" section placed before any experiments was filed under results), both fixed.
- The PyMuPDF parser is also tested on `pdflatex` output in `tests/samples/latex_*.pdf`.
- arXiv API and OpenAlex response layouts were checked against live responses on 2026-12-02.
- **Not yet run:** Semantic Scholar with a key, the OpenAlex search inside verification, and
  GROBID on real papers (the TEI test file is hand-written to GROBID's format).
- Writing `papers.embedding` is untested (the test database had no pgvector).
- IEEE-style PDFs are not split into sections by the PyMuPDF parser (their headings are not
  bold or larger than the body text); they take the `full_text` fallback.

## Seed set
`data/seed_ids.txt` has 50 arXiv ids: 40 cited by the survey arXiv:2412.19442 and published on
or before 2024-12-27 (the survey's first version, used as the seed cutoff), plus 10 newer
papers from 2025-2026 picked to cover each technique family. Scope: inference-time compression
of the KV cache for text LLMs (eviction, merging, quantization, low-rank) and two benchmark
papers. Left out: architectures that need training from scratch, multimodal-only methods and
serving systems. Every id and title was read from the arXiv API.

## Known limits (for the report's "what went wrong")
- **Verification reads titles and abstracts only.** A paper that runs method X on benchmark Y
  but names Y only in its experiments section is not found, so `confirmed_empty` means "no
  title/abstract evidence", not proof. OpenAlex does search full text, but a hit only counts
  if the title or abstract names both entities. The hand check (A12) measures how often this
  bites.
- **A mention is not always an evaluation.** An abstract can name a benchmark it only
  discusses. In practice most hits are papers that used the method as a baseline on that
  benchmark, which is real coverage, but the hand check should look for the exception.
- **Year-only dates.** A hit dated only by year counts as newer than the cutoff only when the
  whole year is; a same-year hit is labeled `retrieval_miss`.
- **`in_corpus` hits.** A hit that is already in our paper set is an extraction miss rather
  than a retrieval miss. It keeps the `retrieval_miss` label and is flagged in the evidence.
- **The PyMuPDF parser rejoins hyphenated line ends** ("compres-" + "sion"), which also
  closes up a real hyphen that happened to fall at a line end ("key-" + "value"). Quotes are
  checked against this same text, so the quote check is unaffected.
- Only arXiv PDFs are downloaded. A paper without an arXiv id is kept as `abstract_only`.
- `synonyms.yaml` has a `model` type for base models; the `entities` table's type check has
  no `model` value yet, so base models cannot go into that table without a contract change.
- `.env.example` does not list `OPENALEX_API_KEY` yet (it is read from the environment).
- `contradictions.py` (stretch goal) is not implemented.
