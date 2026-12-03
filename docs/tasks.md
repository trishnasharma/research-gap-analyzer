# Starter issues (copy into GitHub Issues / Project board)

Detailed steps, dates and hand-offs per person: [ROLES.md](ROLES.md).

## Kickoff (all)
- [x] Pick demo topic + 30–50 seed papers (arXiv ids) → `data/seed_ids.txt` (KV-cache compression, 50 ids)
- [ ] Review and freeze `app/schemas.py` + `app/db/init.sql`

## Person A: Data & Verification
Status as of 12/2. Details: [notes/a.md](notes/a.md).
- [x] Seed set: 50 arXiv ids, cutoff 2024-12-27 (survey arXiv:2412.19442) -> `data/seed_ids.txt`
- [x] M1 Semantic Scholar search + batch fetch -> `PaperMeta` (code and tests; not yet run with a key, arXiv API used instead)
- [x] M1 arXiv PDF download with rate limiting (50 of 50 seed PDFs downloaded)
- [x] M1 PDF -> `ParsedPaper` sections (50 seed papers parsed with the built-in parser; GROBID client written, not yet run on real papers)
- [x] M2 Figure extraction (PyMuPDF) for the architecture pass (77 figure files for the seed set)
- [x] M2 Name normalization: synonym table + merge suggestions (table is a starter list; needs a review pass on real extraction output)
- [ ] M3 Empty-cell verification: targeted re-search -> labels (code and tests done; needs extraction output and an OpenAlex key to run)
- [ ] M3 `closed_later` check (part of verification; same blockers)
- [x] M3 Cost/latency logging + extract-once cache (`app/db/store.py`, `app/db/file_cache.py`)
- [ ] M3 Hand check of 20 labels with C -> precision per label
- [ ] Report: background, related work, retrieval and verification (draft in progress)

## Person B: Extraction & Gap Engine
- [ ] M1 Text pass prompt + structured output on 5 papers
- [ ] M1 Quote check wired into extraction (drop/flag ungrounded items)
- [ ] M2 Architecture pass (text + figure image) → `ArchitectureGraph`
- [ ] M2 Coverage matrix from normalized entities
- [ ] M2 Single-prompt baseline
- [ ] M2 Batch API path for full runs
- [ ] M3 Gap cards (stated / structural / architecture) with evidence
- [ ] M3 Parameter-count consistency check
- [ ] Report: system design, extraction, gap generation

## Person C: Evals & Dashboard
- [ ] M1 Dashboard: coverage heatmap + click-through to papers (on fixtures)
- [ ] M1 Hand-label 15–20 papers → `evals/golden/`
- [ ] M2 Extraction F1 eval + CI threshold
- [ ] M2 Architecture ground truth from Hugging Face configs + eval
- [ ] M2 Architecture diagram + diff view
- [ ] M3 Gap card view with evidence + verification labels
- [ ] M3 Peer rating form (ours vs. baseline, blinded) + analysis
- [ ] Report: evaluation, results, visualization
