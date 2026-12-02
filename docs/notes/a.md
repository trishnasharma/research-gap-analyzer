# Person A notes (data & verification)

## How to run my steps
```bash
docker compose up -d grobid
python -m app.ingest.run --seeds data/seed_ids.txt          # metadata -> PDFs -> data/parsed/*.json + figures
python -m app.normalize.synonyms data/extractions/records.json   # print merge suggestions to review
python -m app.analyze.verify_cells --cells data/coverage.json --cutoff YYYY-MM-DD --review-sheet data/review.csv
```
Everything is cached on disk (`data/raw`, `data/pdfs/index.json`, `data/tei`, `data/verifications.json`),
so a re-run only does the missing work. Delete the cache file to force a re-fetch.

## Decisions
- **Section mapping.** Keyword table in `app/parse/grobid_client.py`. A top-level heading that
  matches nothing and comes right after the introduction / related work is taken as the method
  section (papers name it after the method). Subsections stay with their parent, except a
  heading that says "limitations". Lettered sections and GROBID's annex are `appendix`.
- **Full-text fallback.** If a paper ends up with neither `method` nor `experiments`, its
  sections are `{abstract, full_text}` and `app.ingest.run` prints its id for a check by eye.
  `full_text` replaces the sections rather than sitting next to them, because the text pass
  joins every section into the prompt and would otherwise send the paper twice.
- **Figures.** Embedded raster images, largest first. Vector figures are not listed as images
  by PyMuPDF, so then the pages with a "Figure N" caption are rendered whole.
- **Normalization never merges on similarity alone.** Similar names are printed as suggestions;
  approved ones go into `app/normalize/synonyms.yaml`. Names whose numbers differ are never
  suggested (LongBench vs. LongBench v2).
- **Extract-once cache.** `app/db/store.py` for Postgres, `app/db/file_cache.py` for working
  without Docker; same calls. Changing a paper's `pdf_hash` drops its cached extractions.

## Known limits (for the report's "what went wrong")
- **Verification reads titles and abstracts only.** A paper that runs method X on benchmark Y
  but names Y only in its experiments section is not found, so `confirmed_empty` means "no
  title/abstract evidence", not proof. The hand check in A12 measures how often that bites.
- **Year-only dates.** A hit dated only by year counts as newer than the cutoff only when the
  whole year is; a same-year hit is labeled `retrieval_miss`.
- **`in_corpus` hits.** A hit that is already in our paper set is an extraction miss rather
  than a retrieval miss. It keeps the `retrieval_miss` label and is flagged in the evidence.
- **Not run against live services yet.** Tests use recorded/mocked responses. The Postgres
  helpers were run against a plain Postgres 16 without pgvector, so writing `papers.embedding`
  is the one path with no test behind it.
- `synonyms.yaml` has a `model` type for base models; the `entities` table's type check has
  no `model` value yet, so base models cannot go into that table without a contract change.
